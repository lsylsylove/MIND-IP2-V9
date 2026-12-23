from tqdm import tqdm
import pandas as pd
import numpy as np
import os
from loguru import logger
import random
import pickle
import json
from pathlib import Path


def _source_stamp(filename):
    stat = Path(filename).stat()
    return [stat.st_size, stat.st_mtime_ns]

def behavior_cache_dir(config, stage):
    if config.get('behavior_cache_dir'):
        return Path(config.behavior_cache_dir) / stage
    return Path(config.data_dir) / config.dataset / stage

def preprocess_behav(config, stage:str) -> bool:
    data_dir = config.data_dir
    dataset = config.dataset
    behav_path = os.path.join(data_dir, dataset, stage, 'behaviors.tsv')
    
    cache_dir = behavior_cache_dir(config, stage)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lis_files = os.listdir(cache_dir)
    metadata_path = cache_dir / 'behavior_metadata.json'
    metadata = dict(version=3, history_min=config.get('user_log_min', 1),
                    history_max=config.user_log_length, npratio=config.npratio,
                    seed=config.seed, source=_source_stamp(behav_path),
                    news_source=_source_stamp(Path(data_dir) / dataset / stage / 'news.tsv'))
    valid_cache = metadata_path.exists() and json.loads(metadata_path.read_text()) == metadata
    if valid_cache and 'behavior_parsed.tsv' in lis_files and 'user2int.tsv' in lis_files and 'news2id.pkl' in lis_files and config.force_new != True:
        logger.warning("Preprocessed files found! Exit prep stage. Don't use outdated files!")
        return True
    
    logger.info(f"Process behavior data: {behav_path}")
    
    # * * * newsID map to index * * *
    news = pd.read_table(os.path.join(data_dir, config.dataset, stage, 'news.tsv'), sep='\t', header=None, names=[
                  'id', 'category', 'subcategory', 'title', 'abstract', 'url',
                  'title_entities', 'abstract_entities'
              ], quotechar=" ")
    news_id_map = dict(zip(news.id.tolist(), range(len(news))))
    with open(cache_dir / 'news2id.pkl', "wb") as pf:
        pickle.dump(news_id_map, pf)

    # * * * Behavior file parse * * *
    behaviors = pd.read_table(
        behav_path,
        header=None,
        names=['impression_id', 'user', 'time', 'clicked_news', 'impressions'])
    behaviors.impressions = behaviors.impressions.str.split()

    user2int = {}
    for row in behaviors.itertuples(index=False):
        if row.user not in user2int:
            user2int[row.user] = len(user2int) + 1
    
    user2int_path = cache_dir / 'user2int.tsv'
    pd.DataFrame(user2int.items(), columns=['user',
                                            'int']).to_csv(user2int_path,
                                                           sep='\t',
                                                           index=False)
    behaviors.dropna(subset=['clicked_news'], inplace=True)
    behaviors.dropna(subset=['impressions'], inplace=True)
    behaviors = behaviors[behaviors.clicked_news.str.split().str.len() >= config.get('user_log_min', 1)]
    behaviors = behaviors.reset_index(drop=True)
    # change userID into index IDs
    for row in behaviors.itertuples():
        behaviors.at[row.Index, 'user'] = user2int[row.user]
        sep_hist = row.clicked_news.split(' ')
        if len(sep_hist) > config.user_log_length:
            sep_hist = sep_hist[-config.user_log_length:]
            behaviors.at[row.Index, 'clicked_news'] = " ".join(sep_hist)
    # negative sampling
    if stage == 'train':
        sampling_rng = random.Random(config.seed)
        for row in tqdm(behaviors.itertuples(), desc="Balancing data"):
            positive = iter([x for x in row.impressions if x.endswith('1')])
            negative = [x for x in row.impressions if x.endswith('0')]
            sampling_rng.shuffle(negative)
            negative = iter(negative)
            pairs = []
            try:
                while True:
                    pair = [next(positive)]
                    for _ in range(config.npratio):
                        pair.append(next(negative))
                    pairs.append(pair)
            except StopIteration:
                pass
            behaviors.at[row.Index, 'impressions'] = pairs
        # unfold rows with multiple positive samples
        behaviors = behaviors.explode('impressions').dropna(
            subset=["impressions"]).reset_index(drop=True)
    behaviors[['candidate_news', 'clicked']] = pd.DataFrame(
        behaviors.impressions.map(
            lambda x: (' '.join([e.split('-')[0] for e in x]), ' '.join(
                [e.split('-')[1] for e in x]))).tolist())
    
    target = cache_dir / 'behavior_parsed.tsv'
    behaviors.to_csv(
        target,
        sep='\t',
        index=False,
        columns=['user', 'clicked_news', 'candidate_news', 'clicked'])
    metadata_path.write_text(json.dumps(metadata, indent=2))
    logger.success(f"Process behavior data done!")
    return True


def category_mapping(config) -> bool:
    if config.force_new != True:
        return True

    news = pd.read_table(os.path.join(config.data_dir, config.dataset, "train", 'news.tsv'), sep='\t', header=None, names=[
                  'id', 'category', 'subcategory', 'title', 'abstract', 'url',
                  'title_entities', 'abstract_entities'
              ], quotechar=" ")
    test_news = pd.read_table(os.path.join(config.data_dir, config.dataset, "test", 'news.tsv'), sep='\t', header=None, names=[
                  'id', 'category', 'subcategory', 'title', 'abstract', 'url',
                  'title_entities', 'abstract_entities'
              ], quotechar=" ")
    
    join_cat = set(news.category.unique()) | set(test_news.category.unique())
    join_subcat = set(news.subcategory.unique()) | set(test_news.subcategory.unique())

    lt_cat = {cat: i for i, cat in enumerate(join_cat)}
    lt_subcat = {cat: i for i, cat in enumerate(join_subcat)}
    
    for stage in ["train", "test"]:
        with open(os.path.join(config.data_dir, config.dataset, stage, "cat2id.pkl"), "wb") as pf:
            pickle.dump(lt_cat, pf)

        with open(os.path.join(config.data_dir, config.dataset, stage, "subcat2id.pkl"), "wb") as pf:
            pickle.dump(lt_subcat, pf)

    return True

def entity_embedding_mapping(config) -> int:
    mapping_root = Path(config.data_dir) / config.dataset
    manifest = mapping_root / 'mapping_metadata.json'
    sources = {f'{stage}/{name}': _source_stamp(mapping_root / stage / name)
               for stage in ['train', 'test'] for name in ['news.tsv', 'entity_embedding.vec']}
    metadata = dict(version=2, sources=sources)
    files = [mapping_root / stage / name for stage in ['train', 'test']
             for name in ['cat2id.pkl', 'subcat2id.pkl', 'ent2id.pkl']]
    if (not config.force_new and all(p.exists() for p in files) and manifest.exists()
            and json.loads(manifest.read_text()) == metadata):
        return True
    embedding_grid = pd.read_table(os.path.join(config.data_dir, config.dataset, "train", "entity_embedding.vec"), sep='\t', header=None, )
    embedding_grid_test = pd.read_table(os.path.join(config.data_dir, config.dataset, "test", "entity_embedding.vec"), sep='\t', header=None, )
    
    merged = pd.concat([embedding_grid, embedding_grid_test], axis=0, ignore_index=True)
    merged.drop_duplicates(subset=0, inplace=True)

    padding_pos = np.zeros((1, config.ent_dim))
    entities_emb = merged.iloc[:, 1:-1].values.astype(np.float32)
    
    # * build the entiy2id cast table. Counting from 1, position 0 reserved for padding
    entity_vocab = merged[0].tolist()
    vocab_dict = dict(zip(entity_vocab, range(1, len(entity_vocab)+1)))

    news = pd.read_table(os.path.join(config.data_dir, config.dataset, "train", 'news.tsv'), sep='\t', header=None, names=[
                  'id', 'category', 'subcategory', 'title', 'abstract', 'url',
                  'title_entities', 'abstract_entities'
              ], quotechar=" ")
    test_news = pd.read_table(os.path.join(config.data_dir, config.dataset, "test", 'news.tsv'), sep='\t', header=None, names=[
                  'id', 'category', 'subcategory', 'title', 'abstract', 'url',
                  'title_entities', 'abstract_entities'
              ], quotechar=" ")
    
    join_cat = sorted(set(news.category.unique()) | set(test_news.category.unique()))
    join_subcat = sorted(set(news.subcategory.unique()) | set(test_news.subcategory.unique()))

    # * build the cat2id cast table. Counting start from #entities
    # Zero is padding; entity ids occupy 1..N. Category ids must start at N+1.
    start = len(entity_vocab) + 1
    lt_cat = dict(zip(join_cat, range(start, start+len(join_cat))))
    start += len(join_cat)
    lt_subcat = dict(zip(join_subcat, range(start, start+len(join_subcat))))

    # * write all cast tables to multiple positions
    for stage in ["train", "test"]:
        with open(os.path.join(config.data_dir, config.dataset, stage, "cat2id.pkl"), "wb") as pf:
            pickle.dump(lt_cat, pf)

        with open(os.path.join(config.data_dir, config.dataset, stage, "subcat2id.pkl"), "wb") as pf:
            pickle.dump(lt_subcat, pf)

        with open(os.path.join(config.data_dir, config.dataset, stage, "ent2id.pkl"), "wb") as pf:
            pickle.dump(vocab_dict, pf)

    catgory_embs = np.random.rand(len(lt_cat), config.ent_dim)
    subcat_embs = np.random.rand(len(lt_subcat), config.ent_dim)

    full_embeddings = np.concatenate([padding_pos, entities_emb, catgory_embs, subcat_embs])

    # * only write to one place, since embedding initialization only happen once.
    full_embeddings.dump(os.path.join(config.data_dir, config.dataset, stage, "entemb.pkl"))
    manifest.write_text(json.dumps(metadata, indent=2))

    return None
