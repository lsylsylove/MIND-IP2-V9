import torch
import json
import pickle
from torch import nn
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
import os
from os import path
import random
from loguru import logger
from src import utils
from tqdm import tqdm
import pickle


def load_ent_embedding(dpath:str):
    embedding_grid = pd.read_table(path.join(dpath, "entity_embedding.vec"), sep='\t', header=None, )
    vocabulary = embedding_grid.iloc[:, 0]  # column 0: entity ID
    vectors = embedding_grid.iloc[:, 1:-1] # last column: nan!

    word_vectors = {}
    for i in range(len(vocabulary)):
        word = vocabulary[i]
        vector = vectors.iloc[i].values.astype(np.float32)
        word_vectors[word] = vector

    ent_map = { k:i for i, k in enumerate(word_vectors)}
    # entity ID-embedding index mapping dict
    return ent_map, word_vectors


class newsArchiveDataset(Dataset):
    """Tokenize each article once; impressions share the resulting arrays."""

    def __init__(self, config, stage='train'):
        self.config = config
        root = path.join(config.data_dir, config.dataset, stage)
        self.tokenizer = AutoTokenizer.from_pretrained(config.bert_path)
        for name in ['ent2id', 'cat2id', 'subcat2id']:
            with open(path.join(root, name + '.pkl'), 'rb') as handle:
                setattr(self, {'ent2id': 'ent_map', 'cat2id': 'cat2id', 'subcat2id': 'subcat2id'}[name], pickle.load(handle))
        self.org_newsgrid = pd.read_table(path.join(root, 'news.tsv'), sep='\t', header=None,
            names=['id', 'category', 'subcategory', 'title', 'abstract', 'url',
                   'title_entities', 'abstract_entities'], quotechar=' ')
        self.news_id = dict(zip(self.org_newsgrid.id, range(len(self.org_newsgrid))))
        self._items = []
        for offset in tqdm(range(0, len(self.org_newsgrid), 1024), desc=f'Tokenize {stage}'):
            rows = self.org_newsgrid.iloc[offset:offset + 1024]
            encoded = self.tokenizer(rows.title.fillna('').tolist(), add_special_tokens=True,
                truncation=True, max_length=config.num_words_title, padding='max_length')
            for i, row in enumerate(rows.itertuples(index=False)):
                entities = json.loads(row.title_entities) if isinstance(row.title_entities, str) else []
                ids = [self.ent_map[e['WikidataId']] for e in entities if e['WikidataId'] in self.ent_map]
                self._items.append([encoded['input_ids'][i], encoded['attention_mask'][i], ids,
                                    self.cat2id[row.category], self.subcat2id[row.subcategory]])
        logger.info(f'News archive ready: {stage}, {len(self)} articles')

    def __getitem__(self, index):
        return self._items[index]

    def __len__(self):
        return len(self._items)

    @property
    def sta_cat(self):
        return len(self.cat2id)

    @property
    def sta_subcat(self):
        return len(self.subcat2id)

    @property
    def sta_ent(self):
        return len(self.ent_map)

    @property
    def emb_size(self):
        return self.sta_cat + self.sta_subcat + self.sta_ent + 1


class preDataLoader(DataLoader):
    def __init__(self, data:newsArchiveDataset, config, shuffle=True):
        self.data = data
        self.batch_size = config.pretrain_batch
        # ! caution! pretrain batch and batch size are two different params
        self.shuffle = shuffle
        self.config = config
        self.indices = list(range(len(data)))
        if shuffle:
            random.shuffle(self.indices)
        self.batch_num = 0

    def __len__(self):
        return (len(self.data) + self.batch_size - 1) // self.batch_size

    def num_batches(self):
        return len(self.data) / float(self.batch_size)

    def _process(self, idx_iter):
        tokens = []
        masks = []
        embeddings = []
        pos_index = []
        cat_ids = []
        subcat_ids = []
        for j, i in enumerate(idx_iter):
            news_entity = self.data[i]
            tokens.append(news_entity[0])
            masks.append(news_entity[1])
            if (ne_len:=len(news_entity[2])) != 0:
                embeddings.append([news_entity[3], news_entity[4]]+ news_entity[2])
            else:
                embeddings.append([news_entity[3], news_entity[4]])
            # batch-agnostic style!
            pos_index.extend([j]*1)
                # add a place-holder
            # will consider news without entities (by inserting zero)
            cat_ids.append(news_entity[3])
            subcat_ids.append(news_entity[4])
        return (tokens, masks, embeddings, pos_index, cat_ids, subcat_ids)

    def _cuda(self, data_items):
        return (torch.tensor(data_items[0], device=self.config.device),
                torch.tensor(data_items[1], device=self.config.device),
                pad_sequence([torch.tensor(x, dtype=torch.long) for x in data_items[2]], batch_first=True, padding_value=0).to(self.config.device),
                data_items[3],
                torch.tensor(data_items[4], device=self.config.device),
                torch.tensor(data_items[5], device=self.config.device))

    def __iter__(self):
        self.indices = list(range(len(self.data)))
        if self.shuffle:
            random.shuffle(self.indices)
        return self

    def __next__(self):
        if self.indices != []:
            idxs = self.indices[:self.batch_size]
            batch = self._process(idxs)
            self.indices = self.indices[self.batch_size:]
            # * Only consider title and title-ents only
            batch = self._cuda(batch)
            return batch
        else:
            raise StopIteration

    def get(self):
        self.reset()
        return self.__next__()

    def reset(self):
        self.indices = list(range(len(self.data)))
        if self.shuffle: random.shuffle(self.indices)


class MindDataset(Dataset):
    """Keep impression ids only instead of duplicating every historical article."""

    def __init__(self, config, stage, news):
        self.config, self.stage, self.news_set = config, stage, news
        self.news_id = news.news_id
        if stage != 'train' and config.get('full_dev_eval', False):
            rows = []
            with open(path.join(config.data_dir, config.dataset, stage, 'behaviors.tsv')) as handle:
                for line in handle:
                    fields = line.rstrip('\r\n').split('\t')
                    if len(fields) != 5:
                        raise ValueError('Invalid raw dev impression')
                    items = [candidate.rsplit('-', 1) for candidate in fields[4].split()]
                    if not items or any(label not in ['0', '1'] for _, label in items):
                        raise ValueError('Full dev evaluation requires labeled candidates')
                    rows.append((' '.join(fields[3].split()[-config.user_log_length:]),
                                 ' '.join(nid for nid, _ in items),
                                 ' '.join(label for _, label in items)))
            self._rows = np.asarray(rows, dtype=object)
            return
        from src.preprocess import behavior_cache_dir
        self.behaviors_parsed = pd.read_table(
            behavior_cache_dir(config, stage) / 'behavior_parsed.tsv',
            dtype={'clicked': str, 'clicked_news': str, 'candidate_news': str})
        self._rows = self.behaviors_parsed[['clicked_news', 'candidate_news', 'clicked']].to_numpy()

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        history, candidates, labels = self._rows[index]
        def bundle(ids):
            records = [self.news_set[self.news_id[nid]] for nid in ids.split()]
            return ([n[0] for n in records], [n[1] for n in records],
                    [[n[3], n[4]] + n[2] for n in records],
                    [n[3] for n in records], [n[4] for n in records])
        hist, cand = bundle(history), bundle(candidates)
        return (hist[0], cand[0], hist[1], cand[1], hist[2], cand[2],
                hist[3], cand[3], hist[4], cand[4], labels)


class MINDloader(DataLoader):
    def __init__(self, data:MindDataset, config, shuffle=True, stage="train"):
        self.data = data
        self.batch_size = config.batch_size
        # ! caution! pretrain_batch and batch_size are two different params
        self.shuffle = shuffle
        self.config = config
        self.indices = list(range(len(data)))
        if shuffle:
            random.shuffle(self.indices)
        self.stage = stage
        self.batch_num = 0

    def __len__(self):
        return (len(self.data) + self.batch_size - 1) // self.batch_size

    def num_batches(self):
        return len(self.data) / float(self.batch_size)

    def _process(self, idx_iter):
        hist_tokens = []
        hist_masks = []
        impress_tokens = []
        impress_masks = []
        length_record = []
        impress_length_record = []
        hist_ents = []
        impression_ents = []
        hist_cat = []
        hist_subcat = []
        impression_cat = []
        impression_subcat = []
        ground_truth = []
        for j, i in enumerate(idx_iter):
            news_entity = self.data[i]
            # history news tokens, sample news tokens, ground_truth
            hist_tokens.extend(news_entity[0])
            impress_tokens.extend(news_entity[1])
            hist_masks.extend(news_entity[2])
            impress_masks.extend(news_entity[3])
            length_record.append(len(news_entity[0]))
            impress_length_record.append(len(news_entity[1]))
            hist_cat.extend(news_entity[6])
            hist_subcat.extend(news_entity[8])
            impression_cat.extend(news_entity[7])
            impression_subcat.extend(news_entity[9])
            if self.stage == "train":
                ground_truth.append(0)
            else:
                ground_truth.append([int(x) for x in news_entity[-1].split(" ")])
            hist_ents.extend(news_entity[4])
            impression_ents.extend(news_entity[5])

        return [hist_tokens, impress_tokens, hist_masks,
                impress_masks, length_record, impress_length_record,
                hist_ents, impression_ents, hist_cat, impression_cat, hist_subcat, impression_subcat, ground_truth]

    def _cuda(self, data_items):
        data_items[6] = [torch.tensor(its) for its in data_items[6]]
        data_items[7] = [torch.tensor(its) for its in data_items[7]]
        return (torch.tensor(data_items[0], device=self.config.device),
                torch.tensor(data_items[1], device=self.config.device),
                torch.tensor(data_items[2], device=self.config.device),
                torch.tensor(data_items[3], device=self.config.device),
                data_items[4],
                torch.tensor(data_items[5], device=self.config.device, requires_grad=False),
                pad_sequence(data_items[6], batch_first=True, padding_value=0).to(self.config.device),
                pad_sequence(data_items[7], batch_first=True, padding_value=0).to(self.config.device),
                torch.tensor(data_items[8], device=self.config.device, requires_grad=False),
                torch.tensor(data_items[9], device=self.config.device, requires_grad=False),
                torch.tensor(data_items[10], device=self.config.device, requires_grad=False),
                torch.tensor(data_items[11], device=self.config.device, requires_grad=False),
                torch.tensor(data_items[-1], device=self.config.device, dtype=torch.long, requires_grad=False) if self.stage == 'train' else data_items[-1])

    def __iter__(self):
        self.indices = list(range(len(self.data)))
        if self.shuffle:
            random.shuffle(self.indices)
        return self

    def __next__(self):
        if self.indices != []:
            idxs = self.indices[:self.batch_size]
            # log ids inside a batch
            batch = self._process(idxs)
            self.indices = self.indices[self.batch_size:]
            batch = self._cuda(batch)
            return batch
        else:
            raise StopIteration

    def get(self):
        self.reset()
        return self.__next__()

    def reset(self):
        self.indices = list(range(len(self.data)))
        if self.shuffle: random.shuffle(self.indices)
