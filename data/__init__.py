import os

import torch
import csv
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np

class CRQADataset(Dataset):
    def __init__(
            self,
            csv_path: str,
            image_size: int = 224,

            db_mos_mean: float = None,
            db_mos_std: float = None,
            db_mos_min: float = None,
            db_mos_max: float = None
    ):
        super().__init__()
        assert os.path.exists(csv_path), f"CSV not found: {csv_path}"
        with open(csv_path, encoding="utf-8-sig", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        self.image_size = image_size

        self.img_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

        self.db_mos_mean = db_mos_mean
        self.db_mos_std = db_mos_std
        self.db_mos_min = db_mos_min
        self.db_mos_max = db_mos_max

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        media_path = row["path"]
        mos = float(row["mos"])
        prompt = ""
        if row.get("prompt"):
            prompt = str(row["prompt"])

        image = self._load_image(media_path)
        if self.db_mos_mean is not None and self.db_mos_std is not None:
                mos_normalized = (mos - self.db_mos_mean) / (self.db_mos_std + 1e-8)
        else:
                mos_normalized = mos

        return {
            "image": image,
            "mos": torch.tensor(mos_normalized, dtype=torch.float32),
            "prompt": prompt,
            "path": media_path,
        }

    def _load_image(self, path):
        img = Image.open(path).convert("RGB")
        img = self.img_transform(img)

        return img

class MultiDatabaseDataset(Dataset):
    def __init__(self, db_configs, image_size=224,db_stats=None):
        self.datasets = []
        self.lengths = []
        self.db_names = []

        for db_config in db_configs:
            db_name = db_config['name']

            mean, std, min_val, max_val = None, None, None, None
            if db_stats and db_name in db_stats:
                stats = db_stats[db_name]
                mean = stats.get('mean')
                std = stats.get('std')

            dataset = CRQADataset(
                csv_path=db_config['csv'],
                image_size=image_size,

                db_mos_mean=mean,
                db_mos_std=std,
                # db_mos_min=min_val,
                # db_mos_max=max_val
            )
            self.datasets.append(dataset)
            self.lengths.append(len(dataset))
            self.db_names.append(db_config['name'])

        self.total_length = sum(self.lengths)
        self.cumulative_lengths = np.cumsum([0] + self.lengths[:-1])

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):

        dataset_idx = np.searchsorted(self.cumulative_lengths, idx, side='right') - 1
        local_idx = idx - self.cumulative_lengths[dataset_idx]
        return self.datasets[dataset_idx][local_idx]

from torch.utils.data import Sampler

# class BalancedBatchSampler(Sampler):

#

#

#

#

#

class BalancedBatchSampler(Sampler):

    def __init__(self, dataset_lengths, batch_size, weights=None):

        self.dataset_lengths = dataset_lengths
        self.batch_size = batch_size
        self.num_datasets = len(dataset_lengths)

        if weights is None:

            self.weights = [1.0] * self.num_datasets
        else:
            if len(weights) != self.num_datasets:
                raise ValueError(f"Weight count {len(weights)} must match dataset count {self.num_datasets}")
            self.weights = weights

        total_weight = sum(self.weights)

        proportions = [w / total_weight for w in self.weights]

        self.samples_per_dataset = [int(p * batch_size) for p in proportions]

        current_sum = sum(self.samples_per_dataset)
        remainder = batch_size - current_sum

        sorted_indices = sorted(range(self.num_datasets), key=lambda i: self.weights[i], reverse=True)
        for i in range(remainder):
            idx_to_add = sorted_indices[i % self.num_datasets]
            self.samples_per_dataset[idx_to_add] += 1

        if sum(self.samples_per_dataset) != batch_size:
            raise RuntimeError(f"Invalid batch allocation: expected {batch_size}, got {sum(self.samples_per_dataset)}")

        self.num_batches = min(
            length // spb for length, spb in zip(self.dataset_lengths, self.samples_per_dataset) if spb > 0
        )

        print(f"  [Sampler] Weights: {self.weights}")
        print(f"  [Sampler] Samples per batch: {self.samples_per_dataset} (total {sum(self.samples_per_dataset)})")
        print(f"  [Sampler] Steps per epoch: {self.num_batches}")

    def __iter__(self):

        generators = []
        for length in self.dataset_lengths:
            generators.append(torch.Generator())
            generators[-1].manual_seed(torch.initial_seed() % 2 ** 32)

        dataset_indices = [
            torch.randperm(length, generator=gen).tolist()
            for length, gen in zip(self.dataset_lengths, generators)
        ]

        for batch_idx in range(self.num_batches):
            batch = []
            for i, indices in enumerate(dataset_indices):

                samples_needed = self.samples_per_dataset[i]
                if samples_needed == 0:
                    continue

                start_idx = batch_idx * samples_needed
                end_idx = start_idx + samples_needed

                if end_idx > len(indices):

                    remaining = end_idx - len(indices)
                    selected = indices[start_idx:] + indices[:remaining]
                else:
                    selected = indices[start_idx:end_idx]

                offset = sum(self.dataset_lengths[:i])
                batch.extend([idx + offset for idx in selected])

            yield batch

    def __len__(self):
        return self.num_batches
def crqa_collate_fn(batch):
    return {
        "images": torch.stack([item["image"] for item in batch]),
        "mos": torch.stack([item["mos"] for item in batch]),
        "prompts": [item["prompt"] for item in batch],
        "paths": [item["path"] for item in batch],
    }
