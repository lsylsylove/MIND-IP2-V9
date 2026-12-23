import argparse
import yaml
from attrdict import AttrDict
import os
import time
import json
from pathlib import Path
from contextlib import nullcontext
from torch.nn.utils.rnn import pad_sequence
from src.fast_dataset import FastMINDloader
import torch
from src import common
from loguru import logger
from src import utils
from src.dataset import *
from src.preprocess import preprocess_behav, entity_embedding_mapping
from src.main_model import *
from tqdm import tqdm
from src.utils import calculate_single_user_metric, weight_norm, str2bool
from multiprocessing import Pool
from torch.utils.tensorboard import SummaryWriter
from src.optimizer import *
from src.loss import *
from src.numerics import checked_optimizer_step, save_failure
from src.popularity import load_cold_prior
from src.ranking_metrics import score_ranks
from src.submission import ranks_from_scores

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def load_config(config_file):
    with open(config_file, 'r') as file:
        try:
            config = yaml.safe_load(file)
            return config
        except yaml.YAMLError as e:
            print(f"Error while loading config file: {e}")


class Mainloop():

    def __init__(self, args) -> None:
        self.config = args
        config = AttrDict(
            load_config(args.config))

        for k, v in vars(args).items():
            if v is not None:
                setattr(config, k, v)

        config.root_data_dir = config.data_dir
        config.run_dir = config.get('run_dir', config.model_dir)
        Path(config.model_dir).mkdir(parents=True, exist_ok=True)
        Path(config.run_dir).mkdir(parents=True, exist_ok=True)
        if config.enable_gpu and not torch.cuda.is_available():
            raise RuntimeError('GPU requested but CUDA is unavailable')
        self.amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16,
                          'fp32': None}[config.get('precision', 'bf16')]

        common.set_seed(config.seed)
        self.config = config
        # self.config is the only global configurator that holds all settings.
        logger.add(str(Path(config.run_dir) / 'run.log'), level='DEBUG', rotation='20 MB')
        self.writer = SummaryWriter(str(Path(config.run_dir) / 'tensorboard'))
        logger.debug("Log start")
        logger.info(self.config)
        logger.warning(f"Regenerate files? {config.force_new}")
        self.writer.add_text('train/setups', f"```{str(config)}```")

        # set the device into pytorch attribute, because hparams writer only accepts str
        self.config.device = torch.device('cuda:{}'.format(
            config.cuda_index) if config.enable_gpu else 'cpu')
        resolved = {k: str(v) if isinstance(v, torch.device) else v for k, v in config.items()}
        config_name = 'evaluation_config.yaml' if config.mode == 'test' else 'resolved_config.yaml'
        (Path(config.run_dir) / config_name).write_text(yaml.safe_dump(resolved))
        entity_embedding_mapping(config)
        self.scaler = torch.amp.GradScaler('cuda', enabled=config.enable_gpu and self.amp_dtype == torch.float16)

    def autocast(self):
        if self.config.enable_gpu and self.amp_dtype is not None:
            return torch.autocast('cuda', dtype=self.amp_dtype)
        return nullcontext()

    def _init_tester(self, mode="test"):
        if not self.config.get('full_dev_eval', False):
            preprocess_behav(self.config, mode)
        news_dataset = newsArchiveDataset(self.config, mode)
        downstream_ds = MindDataset(self.config, mode, news_dataset)
        logger.success("Downstream test dataset ready!")
        self.config.emb_size = news_dataset.emb_size
        self.eval_archive, self.eval_dataset = news_dataset, downstream_ds

    def pretrain_iter(self):
        """
        Pretrain stage on the training news set. Due to the nature of Self-supervised Learning (SSL),
        there is no validation or test stages.
        """
        pt_dataset = newsArchiveDataset(self.config)
        self.config.emb_size = pt_dataset.emb_size
        logger.info("data loaded")
        pt_loader = preDataLoader(pt_dataset, self.config)
        # *prepare data
        
        model = Ent_Pretrainer(self.config).to(self.config.device)
        num_training_steps = utils.cal_steps(len(pt_dataset), self.config)
        optimizer, scheduler = build_optimizer(model, num_training_steps, self.config, stage="pretrain")
        logger.info("Pretrain start")
        loss_func = NT_xent(self.config.temp)
        loss_title = NoisyLoss(self.config.temp)
        loss_ent = NoisyLoss(self.config.temp)
        model.train()
        model._freeze_partial_bert()

        a, b, c = weight_norm(self.config.alpha, self.config.beta, self.config.delta)
        best_loss = float('inf')
        for ep in range(self.config.pt_epoch):
            loss = 0
            pbar = tqdm(enumerate(pt_loader), total=len(pt_loader), desc=f'Pretrain {ep+1}/{self.config.pt_epoch}')
            for i, ite in pbar:
                if ite[2].shape[0] == 0:
                    logger.error("All negative happens!")
                    # no valid entity embeddings in this batch.
                    continue
                with self.autocast():
                    local_data = model(ite)
                # Contrastive similarities and exponentials remain in float32.
                local_data = tuple(x.float() if isinstance(x, torch.Tensor) else x for x in local_data)
                local_loss = loss_func(local_data[:3])
                local_ent_loss = loss_ent((local_data[1], local_data[4]))
                local_title_loss = loss_title((local_data[0], local_data[3]))
                # * intermedia results preserved in the model,
                # then call contrastive learning
                local_closs =  a*local_loss + b*local_title_loss + c*local_ent_loss
                if not torch.isfinite(local_closs):
                    report = save_failure(model, ite, self.config.run_dir, 'pretrain', ep, i, local_closs)
                    raise FloatingPointError(f'Nonfinite pretraining loss at epoch {ep}, batch {i}; {report}')
                # local_closs = a*local_loss
                loss += local_closs.item()
                self.scaler.scale(local_closs).backward()
                try:
                    checked_optimizer_step(model, optimizer, self.scaler,
                                           self.config.get('max_grad_norm', 1.0))
                except FloatingPointError:
                    save_failure(model, ite, self.config.run_dir, 'pretrain', ep, i, local_closs)
                    raise
                scheduler.step()
                optimizer.zero_grad()
                if i%10 == 0:
                    pbar.set_description(f'Current loss (in step): {local_closs:.5f}')
            logger.warning(f'Ep.{ep},loss:{loss:6f}')
            if loss < best_loss:
                best_loss = loss
                utils.save_checkpoit(model, self.config.model_dir, "pre", ep)
                utils.save_checkpoit(model, self.config.model_dir, "pre", 'best')
            self.writer.add_scalar('pretrain/loss', loss / len(pt_loader), ep)

    
    def train_iter(self):
        # * prepare data
        preprocess_behav(self.config, "train")
        news_dataset = newsArchiveDataset(self.config)
        downstream_ds = MindDataset(self.config, "train", news_dataset)
        logger.success("Downstream task dataset ready!")
        loader_class = FastMINDloader if self.config.get('gpu_news_cache', False) else MINDloader
        downstream_dl = loader_class(downstream_ds, self.config, shuffle=True)
        # * init model
        model = IP2(self.config).to(self.config.device)
        
        # * load pretrained news encoder
        initial_checkpoint = self.config.get('initial_checkpoint')
        if initial_checkpoint:
            model.load_state_dict(torch.load(initial_checkpoint, map_location=self.config.device, weights_only=True))
            logger.warning(f'Warm start from model weights only: {initial_checkpoint}; optimizer/scheduler are new')
        elif self.config.pretrain == True:
            pt_ckp_path = (self.config.get('pretrained_encoder')
                           or utils.latest_checkpoint(self.config.model_dir, stage="pre"))
            pt_statedict = torch.load(pt_ckp_path, map_location=self.config.device, weights_only=True)
            model._load_pretrain_encoder(pt_statedict)
        model._freeze_partial_bert()

        start_epoch = int(self.config.get('start_epoch', 0))
        if not 0 <= start_epoch < self.config.epochs or (start_epoch and not initial_checkpoint):
            raise ValueError('start_epoch must be below epochs and requires initial_checkpoint')
        num_training_steps = len(downstream_dl) * (self.config.epochs - start_epoch)
        optimizer, scheduler = build_optimizer(model, num_training_steps, self.config)
        loss_func = nn.CrossEntropyLoss()
        # ! train starts here
        best_loss = float('inf')
        best_auc = float(self.config.get('initial_best_auc', -float('inf')))
        if initial_checkpoint and self.config.get('evaluate_initial', False):
            values = self.test_iter(model=model)
            best_auc = values[0]
            metrics = dict(epoch=start_epoch-1, split=self.config.get('eval_split_name', 'dev'),
                           **dict(zip(['auc', 'mrr', 'ndcg5', 'ndcg10'], values)),
                           **self.last_eval_counts, inherited_checkpoint=str(initial_checkpoint), warm_start=True)
            utils.save_checkpoit(model, self.config.model_dir, 'downstream', 'best')
            (Path(self.config.run_dir) / 'best_metrics.json').write_text(json.dumps(metrics, indent=2))
            (Path(self.config.run_dir) / 'initial_metrics.json').write_text(json.dumps(metrics, indent=2))
        elif initial_checkpoint and 'initial_best_auc' in self.config:
            # Keep the inherited best available even if no later epoch improves it.
            utils.save_checkpoit(model, self.config.model_dir, 'downstream', 'best')
            source_metrics = self.config.get('initial_metrics_path')
            metrics = json.loads(Path(source_metrics).read_text()) if source_metrics else dict(auc=best_auc)
            metrics.update(inherited_checkpoint=str(initial_checkpoint), warm_start=True)
            (Path(self.config.run_dir) / 'best_metrics.json').write_text(json.dumps(metrics, indent=2))
        model.train()
        stale_epochs = 0
        logger.debug("Downstream train start!")
        for ep in range(start_epoch, self.config.epochs):
            loss = 0
            pbar = tqdm(enumerate(downstream_dl), total=len(downstream_dl), desc=f'Train {ep+1}/{self.config.epochs}')
            for i, ds in pbar:
                optimizer.zero_grad()

                with self.autocast():
                    local_data = model(ds)
                    local_loss = loss_func(local_data, ds[-1])
                if not torch.isfinite(local_loss):
                    report = save_failure(model, ds, self.config.run_dir, 'train', ep, i, local_loss, local_data)
                    raise FloatingPointError(f'Nonfinite training loss at epoch {ep}, batch {i}; {report}')
                # * intermedia results preserved in the model,
                # then call contrastive learning
                loss += local_loss.item()
                # local_loss.backward()
                # optimizer.step()
                self.scaler.scale(local_loss).backward()
                try:
                    checked_optimizer_step(model, optimizer, self.scaler,
                                           self.config.get('max_grad_norm', 1.0))
                except FloatingPointError:
                    save_failure(model, ds, self.config.run_dir, 'train', ep, i, local_loss, local_data)
                    raise

                scheduler.step()
            
                if i%10 == 0:
                    pbar.set_description(f'Current loss (in step): {local_loss:.5f}')
            logger.warning(f'Ep.{ep}, loss:{loss:.6f}')
            aucs, mrrs, ndcg5s, ndcg10s = self.test_iter(model=model)
            self.writer.add_scalar('train/loss', loss, ep)
            self.writer.add_scalar('test/auc', aucs, ep)
            self.writer.add_scalar('test/mrr', mrrs, ep)
            self.writer.add_scalar('test/ndcg5', ndcg5s, ep)
            self.writer.add_scalar('test/ndcg10', ndcg10s, ep)
            self.writer.add_scalar('train/lr', scheduler.get_last_lr()[0], ep)

            utils.save_checkpoit(model, self.config.model_dir, 'downstream', 'last')
            metrics = dict(epoch=ep, split=self.config.get('eval_split_name', 'test'),
                           loss=loss / len(downstream_dl), auc=aucs, mrr=mrrs,
                           ndcg5=ndcg5s, ndcg10=ndcg10s, **self.last_eval_counts)
            with open(Path(self.config.run_dir) / 'metrics.jsonl', 'a') as handle:
                handle.write(json.dumps(metrics) + '\n')
            if aucs > best_auc:
                best_auc = aucs
                stale_epochs = 0
                utils.save_checkpoit(model, self.config.model_dir, 'downstream', 'best')
                (Path(self.config.run_dir) / 'best_metrics.json').write_text(json.dumps(metrics, indent=2))
            else:
                stale_epochs += 1
            logger.info(f'Best validation AUC: {best_auc:.5f}')
            if self.config.get('early_stopping_patience', 0) and stale_epochs >= self.config.early_stopping_patience:
                logger.info('Early stopping after {} epochs without full-dev improvement', stale_epochs)
                break

    def test_iter(self, model=None, eval=True):
        """Encode unique articles once, then score every retained dev impression."""
        was_training = model.training
        model.eval()
        archive = self.eval_archive
        cold_prior = load_cold_prior(self.config)
        metadata = {row.id: (row.category, row.subcategory)
                    for row in archive.org_newsgrid.itertuples(index=False)} if cold_prior else {}
        encoder_config = AttrDict(dict(self.config,
            pretrain_batch=self.config.get('eval_news_batch', 256)))
        loader = preDataLoader(archive, encoder_config, shuffle=False)
        title_vectors, entity_vectors = [], []
        with torch.no_grad(), self.autocast():
            for batch in tqdm(loader, total=len(loader), desc='Encode dev articles'):
                title, entity = model.news_encoder((batch[0], batch[1], batch[2], batch[4]),
                                                    mode='downstream')
                title_vectors.append(title)
                entity_vectors.append(entity)
            title_vectors = torch.cat(title_vectors)
            entity_vectors = torch.cat(entity_vectors)
            # FP32 storage also gives identical dtypes for history padding.
            title_vectors, entity_vectors = title_vectors.float(), entity_vectors.float()
            totals = np.zeros(4, dtype=np.float64)
            counts = np.zeros(4, dtype=np.int64)
            cohorts = {name: dict(impressions=0, totals=np.zeros(4), counts=np.zeros(4, dtype=np.int64))
                       for name in ['history_empty', 'history_1_to_4', 'history_ge_5']}
            invalid_auc = 0
            rows = self.eval_dataset._rows
            eval_batch_size = self.config.get('eval_batch_size', self.config.batch_size)
            for offset in tqdm(range(0, len(rows), eval_batch_size), desc='Evaluate dev'):
                batch_rows = rows[offset:offset + eval_batch_size]
                histories = [torch.tensor([archive.news_id[nid] for nid in row[0].split()],
                                           device=self.config.device, dtype=torch.long) for row in batch_rows]
                candidates = [torch.tensor([archive.news_id[nid] for nid in row[1].split()],
                                            device=self.config.device) for row in batch_rows]
                def front_pad(vectors):
                    if not any(len(index) for index in histories):
                        return torch.zeros(len(histories), 1, self.config.news_dim, device=self.config.device)
                    return pad_sequence([vectors[index].flip(0) for index in histories],
                                        batch_first=True).flip(1)
                lengths = torch.tensor([len(index) for index in histories], device=self.config.device)
                width = max(1, int(lengths.max()))
                mask = torch.arange(width, device=self.config.device)[None, :] >= width - lengths[:, None]
                user, user_ent = model.get_user_vector(front_pad(title_vectors), mask,
                                                       front_pad(entity_vectors))
                candidate_ids = torch.cat(candidates)
                groups = torch.tensor([len(index) for index in candidates], device=self.config.device)
                scores = model.get_prediction_reduced(title_vectors[candidate_ids],
                    entity_vectors[candidate_ids], groups, user, user_ent)
                flat = torch.cat(scores).float().cpu().numpy()
                predictions = np.split(flat, np.cumsum([len(index) for index in candidates])[:-1])
                for row, prediction in zip(batch_rows, predictions):
                    labels = np.asarray([int(x) for x in row[2].split()])
                    length = len(row[0].split())
                    cohort = cohorts['history_empty' if not length else 'history_1_to_4' if length < 5 else 'history_ge_5']
                    cohort['impressions'] += 1
                    if not length and cold_prior:
                        prediction = np.asarray([cold_prior.score(nid, *metadata[nid]) for nid in row[1].split()])
                    if not np.isfinite(prediction).all():
                        raise FloatingPointError('Nonfinite evaluation scores')
                    if len(np.unique(labels)) < 2:
                        invalid_auc += 1
                        # Preserve MIND metric behavior while reporting every exclusion.
                        if not self.config.get('rank_eval_metrics', False):
                            continue
                    metrics = (score_ranks(labels, ranks_from_scores(prediction)) if self.config.get('rank_eval_metrics', False)
                               else np.asarray(calculate_single_user_metric((labels, prediction))))
                    valid = np.isfinite(metrics)
                    totals[valid] += metrics[valid]
                    counts[valid] += 1
                    cohort['totals'][valid] += metrics[valid]
                    cohort['counts'][valid] += 1
        if not (counts > 0).all():
            raise ValueError('No valid evaluation impressions')
        values = totals / counts
        self.last_eval_counts = dict(impressions=len(rows), valid_impressions=int(counts[0]),
                                     invalid_auc_impressions=invalid_auc)
        self.last_eval_counts['history_cohorts'] = {}
        for name, cohort in cohorts.items():
            means = np.divide(cohort['totals'], cohort['counts'], out=np.full(4, np.nan), where=cohort['counts'] > 0)
            self.last_eval_counts['history_cohorts'][name] = dict(impressions=cohort['impressions'],
                **{key: float(value) if np.isfinite(value) else None
                   for key, value in zip(['auc', 'mrr', 'ndcg5', 'ndcg10'], means)})
        logger.warning('AUC: {:.5f} MRR: {:.5f} nDCG@5: {:.5f} nDCG@10: {:.5f}', *values)
        logger.info('Evaluation counts: {}', self.last_eval_counts)
        if eval and was_training:
            model.train()
        return tuple(float(value) for value in values)

    def dry_run(self):
        r"""
        Dry-run for new feature test!
        """
        preprocess_behav(self.config, "train")
        news_dataset = newsArchiveDataset(self.config)
        downstream_ds = MindDataset(self.config, "train", news_dataset)
        logger.success("Downstream task dataset ready!")
        downstream_dl = MINDloader(downstream_ds, self.config, shuffle=True)
        for i, ds in enumerate(downstream_dl):
            print(ds)
            time.sleep(3)

    def exec(self):
        # ! Main entrance
        if self.config.mode == 'pretrain' or (self.config.pretrain and not self.config.get('reuse_pretrain', False)
                                            and self.config.mode in ['train', 'train_test']):
            logger.warning("Pre-train stage")
            self.pretrain_iter()
        if self.config.mode in ['train', 'train_test']:
            self._init_tester()
            self.train_iter()
        if 'test' in self.config.mode:
            if not hasattr(self, 'eval_archive'):
                self._init_tester()
            model = IP2(self.config).to(self.config.device)
            checkpoint = self.config.get('checkpoint') or utils.latest_checkpoint(self.config.model_dir, 'downstream')
            model.load_state_dict(torch.load(checkpoint, map_location=self.config.device, weights_only=True))
            logger.info(f'Evaluating trained checkpoint: {checkpoint}')
            model._freeze_partial_bert()
            values = self.test_iter(model=model, eval=False)
            result = dict(checkpoint=checkpoint, split=self.config.get('eval_split_name', 'test'),
                          **dict(zip(['auc', 'mrr', 'ndcg5', 'ndcg10'], values)), **self.last_eval_counts)
            (Path(self.config.run_dir) / 'evaluation.json').write_text(json.dumps(result, indent=2))
        if 'dry-run' in self.config.mode:
            logger.warning("Dry-run for new feature test!")
            self.dry_run()
        self.writer.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument("--mode", type=str, default="train_test",
                        choices=['pretrain', 'train', 'test', 'train_test', 'dry-run'])
    parser.add_argument("--pretrain", type=str2bool, default=True)
    parser.add_argument('--data_dir', '--root_data_dir', dest='data_dir', default=None)
    parser.add_argument('--bert_path', default=None)
    parser.add_argument('--model_dir', default=None)
    parser.add_argument('--run_dir', default=None)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument("--pooler_type",
                        type=str,
                        default='attention',
                        choices=['avg', 'attention', 'cls', 'avg_first_last', 'avg_top2', 'gate'])
    parser.add_argument("--predict_type", type=str, default='cross',
                        choices=['avg', 'cross', 'max', 'cast', 'text', 'entity'])
    args = parser.parse_args()
    mainloop = Mainloop(args)
    mainloop.exec()
