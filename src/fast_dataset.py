"""Shared news features on the training device; only impression ids are assembled."""
import random

import numpy as np
import torch


class FastMINDloader:
    def __init__(self, data, config, shuffle=True, stage='train'):
        self.data, self.config, self.stage = data, config, stage
        self.batch_size, self.shuffle = config.batch_size, shuffle
        self.indices = list(range(len(data)))
        if shuffle:
            random.shuffle(self.indices)
        self.position = 0
        self.epoch = 0
        archive = data.news_set
        cache = getattr(archive, '_device_features', None)
        if cache is None:
            items = archive._items
            self.lengths = np.asarray([len(item[2]) + 2 for item in items], dtype=np.int32)
            entities = np.zeros((len(items), int(self.lengths.max())), dtype=np.int64)
            for index, item in enumerate(items):
                entities[index, :self.lengths[index]] = [item[3], item[4]] + item[2]
            cache = dict(
                tokens=torch.tensor([item[0] for item in items], device=config.device),
                masks=torch.tensor([item[1] for item in items], device=config.device),
                entities=torch.as_tensor(entities, device=config.device),
                categories=torch.tensor([item[3] for item in items], device=config.device),
                subcategories=torch.tensor([item[4] for item in items], device=config.device),
                lengths=self.lengths,
            )
            archive._device_features = cache
        self.cache = cache
        self.lengths = cache['lengths']

    def __len__(self):
        return (len(self.data) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        self.indices = list(range(len(self.data)))
        if self.shuffle:
            random.shuffle(self.indices)
        self.position = 0
        self._crop_rng = random.Random(self.config.seed + 1000003 * self.epoch)
        self.epoch += 1
        return self

    def __next__(self):
        if self.position >= len(self.indices):
            raise StopIteration
        selected = self.indices[self.position:self.position + self.batch_size]
        self.position += len(selected)
        history, candidates, hist_lengths, cand_lengths, labels = [], [], [], [], []
        lookup = self.data.news_id
        for index in selected:
            hist, cand, target = self.data._rows[index]
            h = [lookup[nid] for nid in hist.split()]
            if self.stage == 'train' and len(h) >= 5 and self.config.get('history_crop_probability', 0):
                if self._crop_rng.random() < self.config.history_crop_probability:
                    h = h[-self._crop_rng.randint(1, 4):]
            c = [lookup[nid] for nid in cand.split()]
            history.extend(h)
            candidates.extend(c)
            hist_lengths.append(len(h))
            cand_lengths.append(len(c))
            labels.append(0 if self.stage == 'train' else [int(x) for x in target.split()])
        combined = torch.tensor(history + candidates, device=self.config.device)
        hist_ids, cand_ids = combined[:len(history)], combined[len(history):]
        h_width, c_width = int(self.lengths[history].max()), int(self.lengths[candidates].max())
        cache = self.cache
        return (cache['tokens'][hist_ids], cache['tokens'][cand_ids],
                cache['masks'][hist_ids], cache['masks'][cand_ids], hist_lengths,
                torch.tensor(cand_lengths, device=self.config.device),
                cache['entities'][hist_ids, :h_width], cache['entities'][cand_ids, :c_width],
                cache['categories'][hist_ids], cache['categories'][cand_ids],
                cache['subcategories'][hist_ids], cache['subcategories'][cand_ids],
                torch.tensor(labels, device=self.config.device, dtype=torch.long)
                if self.stage == 'train' else labels)
