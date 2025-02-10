# sampler.py
import math
import numpy as np
import torch.distributed as dist
from torch.utils.data import BatchSampler


class SingleGPUClassBalancedBatchSampler(BatchSampler):
    def __init__(self, labels, num_classes, num_samples, drop_last=True):
        """
        Args:
            labels (list or array-like): List of labels for each example.
            num_classes (int): Number of distinct classes to include in each batch.
            num_samples (int): Number of samples per class.
            drop_last (bool): Whether to drop the last incomplete batch.
        """
        self.labels = np.array(labels)
        self.num_classes = num_classes
        self.num_samples = num_samples
        self.drop_last = drop_last

        # Build a dictionary mapping each label to its indices.
        self.label_to_indices = {}
        for idx, label in enumerate(self.labels):
            self.label_to_indices.setdefault(label, []).append(idx)
        self.unique_labels = list(self.label_to_indices.keys())

        # Dummy sampler (won't actually be used in __iter__)
        self.sampler = list(range(len(self.labels)))
        self.batch_size = self.num_classes * self.num_samples

        super().__init__(self.sampler, self.batch_size, drop_last)

    def __iter__(self):
        # Calculate number of batches based on the unique labels.
        num_batches = len(self.unique_labels) // self.num_classes
        for _ in range(num_batches):
            # Randomly choose num_classes unique labels.
            selected_labels = np.random.choice(
                self.unique_labels, self.num_classes, replace=False
            )
            batch = []
            for label in selected_labels:
                indices = self.label_to_indices[label]
                # If there are not enough samples, sample with replacement.
                if len(indices) < self.num_samples:
                    chosen = np.random.choice(indices, self.num_samples, replace=True)
                else:
                    chosen = np.random.choice(indices, self.num_samples, replace=False)
                batch.extend(chosen)
            yield batch

    def __len__(self):
        return len(self.unique_labels) // self.num_classes


class DDPClassBalancedBatchSampler(SingleGPUClassBalancedBatchSampler):
    def __init__(self, labels, num_classes, num_samples, rank, world_size, drop_last=True):
        """
        Args:
            labels (list or array-like): List of labels for each example.
            num_classes (int): Number of distinct classes to include in each batch.
            num_samples (int): Number of samples per class.
            rank (int): The rank (ID) of the current process.
            world_size (int): Total number of processes.
            drop_last (bool): Whether to drop the last incomplete batch.
        """
        super().__init__(labels, num_classes, num_samples, drop_last)
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        """
        Generate all batches using the parent sampler, then yield only the batches
        assigned to this process (using a simple round-robin strategy).
        """
        all_batches = list(super().__iter__())
        for idx, batch in enumerate(all_batches):
            if idx % self.world_size == self.rank:
                yield batch

    def __len__(self):
        total_batches = super().__len__()
        return math.ceil(total_batches / self.world_size)


class ClassBalancedBatchSampler:
    def __init__(self, labels, num_classes, num_samples, drop_last=True, **kwargs):
        """
        A wrapper that automatically selects the correct sampler for distributed
        or single GPU training.

        Args:
            labels (list or array-like): List of labels for each example.
            num_classes (int): Number of distinct classes per batch.
            num_samples (int): Number of samples per class.
            drop_last (bool): Whether to drop the last incomplete batch.
            **kwargs: Optionally pass 'rank' and 'world_size'. If not provided,
                      the wrapper will try to determine these from torch.distributed.
        """
        # If rank and world_size are explicitly provided, use the DDP sampler.
        if "rank" in kwargs and "world_size" in kwargs:
            self.sampler = DDPClassBalancedBatchSampler(
                labels,
                num_classes,
                num_samples,
                rank=kwargs["rank"],
                world_size=kwargs["world_size"],
                drop_last=drop_last,
            )
        # Otherwise, check if distributed training is initialized.
        elif dist.is_available() and dist.is_initialized():
            self.sampler = DDPClassBalancedBatchSampler(
                labels,
                num_classes,
                num_samples,
                rank=dist.get_rank(),
                world_size=dist.get_world_size(),
                drop_last=drop_last,
            )
        else:
            # Fall back to the single GPU sampler.
            self.sampler = SingleGPUClassBalancedBatchSampler(
                labels, num_classes, num_samples, drop_last=drop_last
            )

    def __iter__(self):
        return iter(self.sampler)

    def __len__(self):
        return len(self.sampler)
