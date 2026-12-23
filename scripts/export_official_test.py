"""Export every official test impression using a frozen, dev-selected checkpoint."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import yaml
from attrdict import AttrDict
from transformers import AutoTokenizer
from tqdm import tqdm

from src.main_model import IP2
from src.submission import iter_impressions, ranks_from_scores, validate_prediction, pack_prediction
from src.popularity import load_cold_prior


def file_sha256(filename):
    digest = hashlib.sha256()
    with open(filename, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def export_predictions(args):
    config = AttrDict(yaml.safe_load(Path(args.config).read_text()))
    checkpoint = Path(args.checkpoint or Path(config.model_dir) / 'downstream-best.pth')
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Trained checkpoint is not ready: {checkpoint}')
    test_dir, output_dir = Path(args.test_dir), Path(args.output_dir)
    for name in ['news.tsv', 'behaviors.tsv']:
        if not (test_dir / name).is_file():
            raise FileNotFoundError(test_dir / name)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_txt, final_zip = output_dir / 'prediction.txt', output_dir / 'prediction.zip'
    if final_txt.exists() or final_zip.exists():
        raise FileExistsError('Use a new output directory to keep existing submissions intact')
    config.device = torch.device(args.device)
    config.enable_gpu = config.device.type == 'cuda'
    config.pooler_type = config.get('pooler_type', 'attention')
    config.predict_type = config.get('predict_type', 'cross')
    if config.predict_type != 'cross':
        raise ValueError('Exporter currently implements the trained cross-gating predictor')
    mapping_dir = Path(config.data_dir) / config.dataset / 'train'
    mappings = {}
    for name in ['ent2id', 'cat2id', 'subcat2id']:
        with (mapping_dir / (name + '.pkl')).open('rb') as handle:
            mappings[name] = pickle.load(handle)
    # Never rebuild vocabularies or resize a trained entity embedding table.
    config.emb_size = sum(len(mapping) for mapping in mappings.values()) + 1
    tokenizer = AutoTokenizer.from_pretrained(config.bert_path)
    stats = dict(articles=0, entity_mentions=0, unknown_entity_mentions=0,
                 unknown_categories=0, unknown_subcategories=0,
                 articles_with_no_known_entity_prefix=0, impressions=0,
                 empty_history_impressions=0, short_history_impressions=0)
    records, news_id, news_metadata = [], {}, {}
    cold_prior = load_cold_prior(config)
    with (test_dir / 'news.tsv').open(encoding='utf-8') as handle:
        for fields in csv.reader(handle, delimiter='\t', quoting=csv.QUOTE_NONE):
            if len(fields) != 8:
                raise ValueError('Invalid news TSV row')
            nid, category, subcategory, title, _, _, entities, _ = fields
            if nid in news_id:
                raise ValueError(f'Duplicate news id: {nid}')
            cat, subcat = mappings['cat2id'].get(category, 0), mappings['subcat2id'].get(subcategory, 0)
            stats['unknown_categories'] += int(cat == 0)
            stats['unknown_subcategories'] += int(subcat == 0)
            ids = [cat, subcat]
            for entity in json.loads(entities or '[]'):
                stats['entity_mentions'] += 1
                eid = mappings['ent2id'].get(entity['WikidataId'])
                if eid is None:
                    stats['unknown_entity_mentions'] += 1
                else:
                    ids.append(eid)
            news_id[nid] = len(records)
            news_metadata[nid] = (category, subcategory)
            records.append((title, ids))
    stats['articles'] = len(records)
    model = IP2(config).to(config.device)
    model.load_state_dict(torch.load(checkpoint, map_location=config.device, weights_only=True))
    model.eval()
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[config.get('precision', 'bf16')]
    def autocast():
        return torch.autocast(config.device.type, dtype=dtype,
            enabled=config.enable_gpu and dtype != torch.float32)
    titles, entity_vectors = [], []
    with torch.inference_mode(), autocast():
        for start in tqdm(range(0, len(records), args.news_batch), desc='Encode official-test news'):
            batch = records[start:start + args.news_batch]
            tokenized = tokenizer([row[0] for row in batch], padding='max_length',
                truncation=True, max_length=config.num_words_title, return_tensors='pt')
            ids = pad_sequence([torch.tensor(row[1], dtype=torch.long) for row in batch],
                               batch_first=True).to(config.device)
            known = ids.ne(0).any(dim=1)
            stats['articles_with_no_known_entity_prefix'] += int((~known).sum())
            # Avoid an all-masked Transformer row; discard its entity vector afterwards.
            ids[~known, 0] = 1
            title, entity = model.news_encoder((tokenized.input_ids.to(config.device),
                tokenized.attention_mask.to(config.device), ids, None), mode='downstream')
            entity[~known] = 0
            if not torch.isfinite(title).all() or not torch.isfinite(entity).all():
                raise FloatingPointError('Nonfinite news representations')
            titles.append(title.float())
            entity_vectors.append(entity.float())
        titles, entity_vectors = torch.cat(titles), torch.cat(entity_vectors)
        temporary = output_dir / 'prediction.txt.incomplete'
        impressions = iter_impressions(test_dir / 'behaviors.tsv', config.user_log_length,
                                        allow_labeled=args.allow_labeled)
        with temporary.open('w', encoding='utf-8') as output, tqdm(desc='Rank test impressions', unit='impression') as progress:
            while True:
                rows = list(itertools.islice(impressions, args.batch_size))
                if not rows:
                    break
                lengths, hist_ids, candidates = [], [], []
                for impression_id, history, candidate_ids in rows:
                    try:
                        hist_ids.extend(news_id[nid] for nid in history)
                        candidates.append([news_id[nid] for nid in candidate_ids])
                    except KeyError as exc:
                        raise ValueError(f'Missing news metadata in impression {impression_id}: {exc}') from exc
                    lengths.append(len(history))
                    stats['empty_history_impressions'] += int(not history)
                    stats['short_history_impressions'] += int(0 < len(history) < config.get('user_log_min', 5))
                width = max(1, max(lengths))
                hist_titles = torch.zeros(len(rows), width, config.news_dim, device=config.device)
                hist_entities = torch.zeros_like(hist_titles)
                lengths_tensor = torch.tensor(lengths, device=config.device)
                mask = (torch.arange(width, device=config.device)[None, :]
                        >= width - lengths_tensor[:, None])
                if hist_ids:
                    owner = torch.repeat_interleave(torch.arange(len(rows), device=config.device),
                        lengths_tensor, output_size=len(hist_ids))
                    starts = lengths_tensor.cumsum(0) - lengths_tensor
                    destination = (owner * width + width - lengths_tensor[owner]
                                   + torch.arange(len(hist_ids), device=config.device) - starts[owner])
                    indices = torch.tensor(hist_ids, device=config.device)
                    hist_titles.flatten(0, 1).index_copy_(0, destination, titles[indices])
                    hist_entities.flatten(0, 1).index_copy_(0, destination, entity_vectors[indices])
                user, user_ent = model.get_user_vector(hist_titles, mask, hist_entities)
                candidate_indices = torch.tensor([i for group in candidates for i in group], device=config.device)
                group_lengths = [len(group) for group in candidates]
                scores = model.get_prediction_reduced(titles[candidate_indices], entity_vectors[candidate_indices],
                    torch.tensor(group_lengths, device=config.device), user, user_ent)
                # One device-to-host transfer per batch, including empty-history rows.
                flat_scores = torch.cat(scores).float().cpu().numpy()
                for row, values in zip(rows, np.split(flat_scores, np.cumsum(group_lengths)[:-1])):
                    if not row[1] and cold_prior:
                        values = np.asarray([cold_prior.score(nid, *news_metadata[nid]) for nid in row[2]])
                    ranks = ranks_from_scores(values)
                    output.write(f'{row[0]} [' + ','.join(map(str, ranks)) + ']\n')
                stats['impressions'] += len(rows)
                progress.update(len(rows))
    checked = validate_prediction(temporary, test_dir / 'behaviors.tsv', args.allow_labeled)
    if checked != stats['impressions']:
        raise ValueError('Incomplete test coverage')
    temporary.replace(final_txt)
    temporary_zip = output_dir / 'prediction.zip.incomplete'
    pack_prediction(final_txt, temporary_zip)
    temporary_zip.replace(final_zip)
    report = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=file_sha256(checkpoint),
                  config=str(Path(args.config).resolve()), config_sha256=file_sha256(args.config),
                  dataset='official-unlabeled-test' if not args.allow_labeled else 'labeled-export-check',
                  test_dir=str(test_dir.resolve()), prediction_sha256=file_sha256(final_txt),
                  input_sha256={name: file_sha256(test_dir / name)
                                for name in ['news.tsv', 'behaviors.tsv']},
                  mapping_sha256={name: file_sha256(mapping_dir / (name + '.pkl'))
                                  for name in mappings},
                  submission_sha256=file_sha256(final_zip), stats=stats,
                  policy='All impressions retained; histories truncated to configured maximum; '
                         'empty-history user vector is zero; unseen entity ids omitted, unseen categories '
                         'use zero; ties resolved in original candidate order. No vocabulary updates.',
                  official_score=None)
    if cold_prior:
        report['cold_start_prior'] = dict(path=config.cold_prior_path,
            sha256=file_sha256(config.cold_prior_path), article_strength=cold_prior.article_strength,
            labels_used='train only')
        report['policy'] += ' Empty histories ranked by the configured training-only CTR prior.'
    (output_dir / 'submission_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='outputs/mind_large_bert_fast/seed42/resolved_config.yaml')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--test-dir', default='/opt/mind-ip2-storage/data/MIND_large/official_test')
    parser.add_argument('--output-dir', default='outputs/mind_large_bert_fast/seed42/official_test')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--news-batch', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--allow-labeled', action='store_true')
    export_predictions(parser.parse_args())
