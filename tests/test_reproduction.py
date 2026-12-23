"""Offline regression checks using a local tiny BERT and synthetic impressions."""
import argparse
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import torch
import yaml
from attrdict import AttrDict
from transformers import BertConfig, BertModel, BertTokenizer

from main import Mainloop
from src.dataset import MindDataset, MINDloader, newsArchiveDataset
from src.main_model import IP2
from src.preprocess import entity_embedding_mapping, preprocess_behav
from src.utils import calculate_single_user_metric
from src.sub_module import Pooler
from types import SimpleNamespace
from src.fast_dataset import FastMINDloader
from src.sdpa import enable_bert_sdpa


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory(prefix='ip2-regression-')
        cls.root = Path(cls.tmp.name)
        bert_dir = cls.root / 'bert'
        bert_dir.mkdir()
        (bert_dir / 'vocab.txt').write_text(
            '\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]',
                       'news', 'world', 'sport', 'article', 'one', 'two']) + '\n')
        BertTokenizer(str(bert_dir / 'vocab.txt')).save_pretrained(bert_dir)
        BertModel(BertConfig(vocab_size=11, hidden_size=768, num_hidden_layers=1,
            num_attention_heads=12, intermediate_size=1024, max_position_embeddings=64)).save_pretrained(bert_dir)
        for stage in ['train', 'test']:
            directory = cls.root / 'data' / 'fixture' / stage
            directory.mkdir(parents=True)
            with (directory / 'news.tsv').open('w') as handle:
                for index in range(1, 13):
                    entity = json.dumps([{'WikidataId': f'Q{index % 3 + 1}'}])
                    handle.write(f'N{index}\tsport\tsub{index % 2}\tnews article one\tabstract\thttps://example.org\t{entity}\t[]\n')
            with (directory / 'entity_embedding.vec').open('w') as handle:
                for index in range(1, 4):
                    handle.write(f'Q{index}\t' + '\t'.join(['0.01'] * 100) + '\t\n')
            histories = ['N1 N2 N3', 'N1 N2 N3 N4 N5', 'N2 N3 N4 N5 N6']
            candidates = ['N7-1 N8-0 N9-0 N10-0 N11-0',
                          'N8-0 N7-1 N10-0 N11-0 N12-0',
                          'N12-1 N11-0 N10-0 N9-0 N8-0']
            if stage == 'test':
                histories.append('N3 N4 N5')
                candidates.append('N7-1')  # Undefined AUC must be counted, not concealed.
            with (directory / 'behaviors.tsv').open('w') as handle:
                for i, (history, candidate) in enumerate(zip(histories, candidates)):
                    handle.write(f'{i+1}\tU{i+1}\t11/15/2019 1:00:00 PM\t{history}\t{candidate}\n')
        config = yaml.safe_load(Path('config.yaml').read_text())
        config.update(data_dir=str(cls.root / 'data'), root_data_dir=str(cls.root / 'data'),
            dataset='fixture', bert_path=str(bert_dir), num_hidden_layers=1,
            num_freeze_layers=0, pretrain_batch=4, pt_epoch=1, batch_size=2,
            epochs=2, user_log_min=3, num_workers=1, force_new=False,
            enable_gpu=torch.cuda.is_available(), precision='bf16' if torch.cuda.is_available() else 'fp32',
            pool_attention_output=True,
            eval_news_batch=4, model_dir=str(cls.root / 'run' / 'model'),
            run_dir=str(cls.root / 'run'), lr_schedule='linear',
            eval_split_name='synthetic-regression-only')
        cls.config = AttrDict(config)
        cls.config_path = cls.root / 'config.yaml'
        cls.config_path.write_text(yaml.safe_dump(config))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def args(self, mode):
        return argparse.Namespace(config=str(self.config_path), mode=mode,
            pretrain=True, pooler_type='attention', predict_type='cross')

    def test_01_fresh_mapping_and_cache_invalidation(self):
        config = AttrDict(dict(self.config))
        entity_embedding_mapping(config)
        directory = self.root / 'data' / 'fixture' / 'train'
        mappings = [pickle.loads((directory / name).read_bytes())
                    for name in ['ent2id.pkl', 'cat2id.pkl', 'subcat2id.pkl']]
        sets = [set(mapping.values()) for mapping in mappings]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertNotIn(0, set.union(*sets))
        preprocess_behav(config, 'train')
        before = (directory / 'behavior_parsed.tsv').read_text()
        self.assertEqual(len(before.splitlines()) - 1, 3)
        config.user_log_min = 5
        preprocess_behav(config, 'train')
        self.assertEqual(len((directory / 'behavior_parsed.tsv').read_text().splitlines()) - 1, 2)
        config.user_log_min = 3
        preprocess_behav(config, 'train')

    def test_02_shared_news_keeps_impressions_and_labels(self):
        config = AttrDict(dict(self.config, device=torch.device('cpu')))
        entity_embedding_mapping(config)
        preprocess_behav(config, 'test')
        archive = newsArchiveDataset(config, 'test')
        dataset = MindDataset(config, 'test', archive)
        sample = dataset[1]
        ids = dataset._rows[1][1].split()
        expected = [archive[archive.news_id[nid]][0] for nid in ids]
        self.assertEqual(sample[1], expected)
        self.assertEqual(sample[-1], '0 1 0 0 0')
        self.assertEqual(len(MINDloader(dataset, config, False, 'test')), 2)

    def test_03_two_stages_checkpoint_reload_and_cached_evaluation(self):
        trainer = Mainloop(self.args('train_test'))
        trainer.exec()
        model_dir = self.root / 'run' / 'model'
        self.assertTrue((model_dir / 'pre-best.pth').is_file())
        self.assertTrue((model_dir / 'downstream-best.pth').is_file())
        result = json.loads((self.root / 'run' / 'evaluation.json').read_text())
        self.assertEqual(result['invalid_auc_impressions'], 1)
        self.assertEqual(result['valid_impressions'], 3)
        pretrain_stamp = (model_dir / 'pre-best.pth').stat().st_mtime_ns
        reader = Mainloop(self.args('test'))
        reader.exec()
        self.assertEqual((model_dir / 'pre-best.pth').stat().st_mtime_ns, pretrain_stamp)
        again = json.loads((self.root / 'run' / 'evaluation.json').read_text())
        for key in ['auc', 'mrr', 'ndcg5', 'ndcg10']:
            self.assertAlmostEqual(result[key], again[key], places=6)
        # Compare caching to the author's original per-impression encoder path in FP32.
        reader.amp_dtype = None
        reader._init_tester()
        model = IP2(reader.config).to(reader.config.device)
        model.load_state_dict(torch.load(model_dir / 'downstream-best.pth',
                                        map_location=reader.config.device, weights_only=True))
        model.eval()
        direct = []
        with torch.no_grad():
            for ds in MINDloader(reader.eval_dataset, reader.config, False, 'test'):
                hist, mask, ent = model.get_news_vector((ds[0], ds[2], ds[6], ds[10]), ds[4])
                cand, cand_ent = model.get_news_vector_reduced((ds[1], ds[3], ds[7], ds[11]), ds[5])
                user, user_ent = model.get_user_vector(hist, mask, ent)
                pred = model.get_prediction_reduced(cand, cand_ent, ds[5], user, user_ent)
                for labels, scores in zip(ds[-1], pred):
                    if len(set(labels)) == 2:
                        direct.append(calculate_single_user_metric((labels, scores.cpu().numpy())))
        cached = reader.test_iter(model, eval=False)
        np.testing.assert_allclose(cached, np.mean(direct, axis=0), atol=1e-8)
        reader.writer.close()

    def test_04_paper_title_attention_receives_gradients(self):
        pooler = Pooler('attention', self.config)
        hidden = torch.randn(2, 5, 768, requires_grad=True)
        outputs = SimpleNamespace(last_hidden_state=hidden, pooler_output=None,
                                  hidden_states=[hidden])
        vector = pooler(torch.ones(2, 5), outputs)
        vector.square().mean().backward()
        self.assertIsNotNone(pooler.mh_att.W_Q.weight.grad)
        self.assertGreater(pooler.mh_att.W_Q.weight.grad.abs().sum().item(), 0)
        self.assertIsNotNone(pooler.norm.weight.grad)

    def test_05_fast_loader_and_history_preserve_tensors_scores_and_gradients(self):
        config = AttrDict(dict(self.config, device=torch.device('cpu'),
                              pooler_type='attention', predict_type='cross'))
        entity_embedding_mapping(config)
        preprocess_behav(config, 'train')
        archive = newsArchiveDataset(config)
        config.emb_size = archive.emb_size
        data = MindDataset(config, 'train', archive)
        slow = iter(MINDloader(data, config, False))
        fast = iter(FastMINDloader(data, config, False))
        reference_batch, fast_batch = next(slow), next(fast)
        for a, b in zip(reference_batch, fast_batch):
            if isinstance(a, torch.Tensor):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            else:
                self.assertEqual(a, b)
        # The remainder is a one-impression batch and must retain its dimensions.
        for a, b in zip(next(slow), next(fast)):
            if isinstance(a, torch.Tensor):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            else:
                self.assertEqual(a, b)
        model = IP2(config).eval()
        original = model(reference_batch)
        original.square().sum().backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        model.config.vectorized_history = True
        optimized = model(fast_batch)
        torch.testing.assert_close(original, optimized, rtol=1e-5, atol=1e-5)
        optimized.square().sum().backward()
        for name, param in model.named_parameters():
            if name in grads:
                torch.testing.assert_close(grads[name], param.grad, rtol=2e-4, atol=1e-4)

    def test_06_sdpa_preserves_masked_bert_outputs_and_gradients(self):
        config = BertConfig(vocab_size=11, hidden_size=48, num_hidden_layers=2,
                            num_attention_heads=3, intermediate_size=64,
                            attention_probs_dropout_prob=0, hidden_dropout_prob=0)
        model = BertModel(config).eval()
        ids = torch.tensor([[2, 5, 6, 3, 0], [2, 5, 3, 0, 0]])
        mask = ids.ne(0)
        original = model(ids, attention_mask=mask).last_hidden_state
        probe = torch.randn_like(original)
        (original * probe).sum().backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        enable_bert_sdpa(model)
        optimized = model(ids, attention_mask=mask).last_hidden_state
        torch.testing.assert_close(original, optimized, rtol=1e-5, atol=1e-5)
        (optimized * probe).sum().backward()
        for name, param in model.named_parameters():
            if name in grads:
                torch.testing.assert_close(grads[name], param.grad, rtol=2e-3, atol=1e-4)

    def test_07_fast_training_reuses_encoder_and_reloads_checkpoint(self):
        run = self.root / 'fast-run'
        config = dict(self.config, gpu_news_cache=True, vectorized_history=True,
                      bert_sdpa=True, chunk_size=4096, epochs=1, reuse_pretrain=True,
                      pretrained_encoder=str(self.root / 'run/model/pre-best.pth'),
                      run_dir=str(run), model_dir=str(run / 'model'))
        config_path = self.root / 'fast-config.yaml'
        config_path.write_text(yaml.safe_dump(config))
        args = self.args('train_test')
        args.config = str(config_path)
        Mainloop(args).exec()
        self.assertFalse((run / 'model/pre-best.pth').exists())
        first = json.loads((run / 'evaluation.json').read_text())
        self.assertEqual(first['valid_impressions'], 3)
        args.mode = 'test'
        Mainloop(args).exec()
        second = json.loads((run / 'evaluation.json').read_text())
        for key in ['auc', 'mrr', 'ndcg5', 'ndcg10']:
            self.assertAlmostEqual(first[key], second[key], places=6)


    def test_08_official_export_keeps_cold_users_and_frozen_vocabulary(self):
        import zipfile
        from scripts.export_official_test import export_predictions, file_sha256
        from src.submission import ranks_from_scores, validate_prediction
        config = AttrDict(dict(self.config, enable_gpu=False, device='cpu',
                              pooler_type='attention', predict_type='cross'))
        entity_embedding_mapping(config)
        directory = self.root / 'data/fixture/train'
        mapping_paths = [directory / (name + '.pkl') for name in ['ent2id', 'cat2id', 'subcat2id']]
        before = [file_sha256(path) for path in mapping_paths]
        config.emb_size = sum(len(pickle.loads(path.read_bytes())) for path in mapping_paths) + 1
        checkpoint = self.root / 'export-check.pth'
        torch.save(IP2(config).state_dict(), checkpoint)
        config_path = self.root / 'export-config.yaml'
        config_path.write_text(yaml.safe_dump(dict(config)))
        test_dir = self.root / 'official_test'
        test_dir.mkdir()
        news = (directory / 'news.tsv').read_text()
        news += 'N13\tunseen\tunseen\tnews one\tabstract\thttps://example.org\t[{"WikidataId":"Q999"}]\t[]\n'
        (test_dir / 'news.tsv').write_text(news)
        (test_dir / 'behaviors.tsv').write_text(
            '91\tU1\ttime\t\tN7 N13\n'
            '92\tU2\ttime\tN1 N2\tN13 N8 N7\n'
            '104\tU3\ttime\tN1 N2 N3 N4 N5\tN9 N10 N11\n')
        output = self.root / 'official-export'
        report = export_predictions(argparse.Namespace(config=str(config_path),
            checkpoint=str(checkpoint), test_dir=str(test_dir), output_dir=str(output),
            device='cpu', news_batch=4, batch_size=2, allow_labeled=False))
        self.assertEqual(report['stats']['impressions'], 3)
        self.assertEqual(report['stats']['empty_history_impressions'], 1)
        self.assertEqual(report['stats']['short_history_impressions'], 1)
        self.assertEqual(report['stats']['unknown_entity_mentions'], 1)
        self.assertEqual(report['stats']['articles_with_no_known_entity_prefix'], 1)
        self.assertIsNone(report['official_score'])
        self.assertEqual(before, [file_sha256(path) for path in mapping_paths])
        self.assertEqual(validate_prediction(output / 'prediction.txt', test_dir / 'behaviors.tsv'), 3)
        lines = (output / 'prediction.txt').read_text().splitlines()
        self.assertEqual(lines[0], '91 [1,2]')
        self.assertEqual([line.split()[0] for line in lines], ['91', '92', '104'])
        # Compare cached export to the original per-impression encoder/predictor.
        archive = newsArchiveDataset(config, 'train')
        reference = IP2(config).eval()
        reference.load_state_dict(torch.load(checkpoint, weights_only=True))
        def encode_input(ids):
            rows = [archive[archive.news_id[nid]] for nid in ids]
            return (torch.tensor([row[0] for row in rows]),
                    torch.tensor([row[1] for row in rows]),
                    torch.nn.utils.rnn.pad_sequence([
                        torch.tensor([row[3], row[4]] + row[2]) for row in rows], batch_first=True),
                    torch.tensor([row[3] for row in rows]))
        with torch.inference_mode():
            hist, mask, hist_ent = reference.get_news_vector(
                encode_input(['N1', 'N2', 'N3', 'N4', 'N5']), [5])
            user, user_ent = reference.get_user_vector(hist, mask, hist_ent)
            cand, cand_ent = reference.get_news_vector_reduced(
                encode_input(['N9', 'N10', 'N11']), [3])
            direct = reference.get_prediction_reduced(cand, cand_ent, torch.tensor([3]), user, user_ent)[0]
        self.assertEqual(json.loads(lines[2].split(' ', 1)[1]), ranks_from_scores(direct.numpy()))
        self.assertEqual(ranks_from_scores([0.1, 0.9, 0.3, 0.6]), [4, 1, 3, 2])
        with zipfile.ZipFile(output / 'prediction.zip') as archive:
            self.assertEqual(archive.namelist(), ['prediction.txt'])
        invalid = output / 'invalid.txt'
        invalid.write_text('91 [1,1]\n' + '\n'.join(lines[1:]) + '\n')
        with self.assertRaisesRegex(ValueError, 'Invalid rank permutation'):
            validate_prediction(invalid, test_dir / 'behaviors.tsv')


    def test_09_warm_start_preserves_source_and_inherited_best(self):
        from scripts.export_official_test import file_sha256
        runtime = AttrDict(dict(self.config, device=torch.device('cpu'),
                               pooler_type='attention', predict_type='cross'))
        entity_embedding_mapping(runtime)
        archive = newsArchiveDataset(runtime, 'train')
        runtime.emb_size = archive.emb_size
        source = self.root / 'warm-start-source.pth'
        torch.save(IP2(runtime).state_dict(), source)
        original_hash = file_sha256(source)
        run = self.root / 'warm-start-run'
        config = dict(self.config, enable_gpu=False, precision='fp32',
                      initial_checkpoint=str(source), initial_best_auc=1.0,
                      start_epoch=1, epochs=2, reuse_pretrain=True,
                      run_dir=str(run), model_dir=str(run / 'model'))
        path = self.root / 'warm-start.yaml'
        path.write_text(yaml.safe_dump(config))
        args = self.args('train_test')
        args.config, args.pretrain = str(path), False
        Mainloop(args).exec()
        self.assertEqual(file_sha256(source), original_hash)
        self.assertFalse((run / 'model/pre-best.pth').exists())
        metrics = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
        self.assertEqual([row['epoch'] for row in metrics], [1])
        best = json.loads((run / 'best_metrics.json').read_text())
        self.assertTrue(best['warm_start'])
        initial = torch.load(source, weights_only=True)
        inherited = torch.load(run / 'model/downstream-best.pth', weights_only=True)
        for name in initial:
            torch.testing.assert_close(initial[name], inherited[name], rtol=0, atol=0)


    def test_10_full_dev_and_cold_prior_match_submission_ranks(self):
        from scripts.build_cold_prior import build
        from scripts.export_official_test import export_predictions
        from scripts.evaluate_rankings import evaluate
        from src.popularity import ColdStartPrior
        config = AttrDict(dict(self.config, enable_gpu=False, device='cpu', precision='fp32',
                               full_dev_eval=True, rank_eval_metrics=True, eval_batch_size=1,
                               pooler_type='attention', predict_type='cross'))
        entity_embedding_mapping(config)
        archive = newsArchiveDataset(config, 'test')
        config.emb_size = archive.emb_size
        checkpoint = self.root / 'full-dev-source.pth'
        torch.save(IP2(config).state_dict(), checkpoint)
        prior_file = self.root / 'train-only-prior.json'
        build(self.root / 'data/fixture/train', prior_file)
        prior = ColdStartPrior(prior_file)
        self.assertGreater(prior.score('N7', 'sport', 'sub1'), prior.score('N8', 'sport', 'sub0'))
        self.assertTrue(np.isfinite(prior.score('unseen', 'unseen', 'unseen')))
        dev = self.root / 'data/fixture/test'
        original = (dev / 'behaviors.tsv').read_text()
        try:
            with (dev / 'behaviors.tsv').open('a') as handle:
                handle.write('100\tU5\ttime\t\tN8-0 N7-1\n')
                handle.write('101\tU6\ttime\t\tN8-0 N7-1\n')
                handle.write('102\tU7\ttime\tN1\tN8-0 N7-1\n')
            run = self.root / 'full-dev-run'
            config.update(cold_prior_path=str(prior_file), cold_prior_strength=50,
                          checkpoint=str(checkpoint), run_dir=str(run), model_dir=str(run / 'model'))
            config_path = self.root / 'full-dev-config.yaml'
            config_path.write_text(yaml.safe_dump(dict(config)))
            args = self.args('test')
            args.config = str(config_path)
            reader = Mainloop(args)
            reader.exec()
            actual = json.loads((run / 'evaluation.json').read_text())
            self.assertEqual(actual['impressions'], 7)
            self.assertEqual(actual['history_cohorts']['history_empty']['impressions'], 2)
            self.assertEqual(actual['history_cohorts']['history_empty']['auc'], 1)
            output = self.root / 'full-dev-export'
            export_predictions(argparse.Namespace(config=str(config_path), checkpoint=str(checkpoint),
                test_dir=str(dev), output_dir=str(output), device='cpu', news_batch=4,
                batch_size=1, allow_labeled=True))
            scored = evaluate(output / 'prediction.txt', dev / 'behaviors.tsv', output / 'rank_metrics.json')
            for key in ['auc', 'mrr', 'ndcg5', 'ndcg10']:
                self.assertAlmostEqual(actual[key], scored['groups']['all'][key], places=7)
            self.assertIn('100 [2,1]', (output / 'prediction.txt').read_text())
        finally:
            (dev / 'behaviors.tsv').write_text(original)

    def test_11_isolated_cache_and_history_crop(self):
        from scripts.export_official_test import file_sha256
        from src.preprocess import behavior_cache_dir
        config = AttrDict(dict(self.config, device=torch.device('cpu'), user_log_min=1,
                              behavior_cache_dir=str(self.root / 'isolated-preprocess'),
                              history_crop_probability=1.0))
        entity_embedding_mapping(config)
        source = self.root / 'data/fixture/train/behavior_parsed.tsv'
        before = file_sha256(source) if source.exists() else None
        preprocess_behav(config, 'train')
        self.assertTrue((behavior_cache_dir(config, 'train') / 'behavior_parsed.tsv').is_file())
        if before:
            self.assertEqual(before, file_sha256(source))
        archive = newsArchiveDataset(config, 'train')
        data = MindDataset(config, 'train', archive)
        loader = FastMINDloader(data, config, shuffle=False)
        self.assertTrue(all(1 <= length <= 4 for batch in loader for length in batch[4]))


if __name__ == '__main__':
    unittest.main()
