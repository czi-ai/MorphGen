import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from data.dataset import CellDataset
from omegaconf import DictConfig
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Sampler
from pytorch_lightning import seed_everything


def get_loader(
    metadata: pd.DataFrame,
    use_numpy: bool,
    img_size: Tuple[int, int],
    augment: bool,
    normalize: bool,
    resize: Tuple[int, int],
    split: str,
    batch_size: int,
    train_contrastive: bool,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    dataloader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": True,
    }
    dataset = CellDataset(
        metadata,
        use_numpy=use_numpy,
        img_size=img_size,
        augment=augment,
        normalize=normalize,
        resize=resize,
        split=split,
    )
    num_positives = 4
    num_classes_per_batch = batch_size // num_positives
    sampler = ClassBalancedBatchSampler(
        metadata["sirna_id"],
        num_classes=num_classes_per_batch,
        num_samples=num_positives,
        drop_last=True,
    )
    if train_contrastive:
        dataloader_kwargs["batch_sampler"] = sampler
    else:
        dataloader_kwargs["batch_size"] = batch_size
        dataloader_kwargs["shuffle"] = shuffle

    return DataLoader(dataset, **dataloader_kwargs)


class ClassBalancedBatchSampler(Sampler):
    def __init__(self, labels, num_classes, num_samples, drop_last=True):
        """
        Args:
            labels (list or array-like): A list of labels for each example in the dataset.
            num_classes (int): The number of distinct classes to include in each batch.
            num_samples (int): The number of samples per class in each batch.
            drop_last (bool): Whether to drop the last incomplete batch.
        """
        self.labels = np.array(labels)
        self.num_classes = num_classes
        self.num_samples = num_samples
        self.drop_last = drop_last

        # Build a dictionary: label -> list of indices
        self.label_to_indices = {}
        for idx, label in enumerate(self.labels):
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)
        self.unique_labels = list(self.label_to_indices.keys())

    def __iter__(self):
        # Determine the number of batches per epoch.
        # Here we choose a number based on the total number of unique labels.
        num_batches = len(self.unique_labels) // self.num_classes
        # seed_everything(0, verbose=False)
        for _ in range(num_batches):
            # Randomly select num_classes unique labels.
            selected_labels = np.random.choice(
                self.unique_labels, self.num_classes, replace=False
            )
            batch = []
            for label in selected_labels:
                indices = self.label_to_indices[label]
                # If there are not enough samples for a class, sample with replacement.
                if len(indices) < self.num_samples:
                    chosen = np.random.choice(indices, self.num_samples, replace=True)
                else:
                    chosen = np.random.choice(indices, self.num_samples, replace=False)
                batch.extend(chosen)
            yield batch

    def __len__(self):
        # Returns the number of batches per epoch.
        return len(self.unique_labels) // self.num_classes


class CellDataModule:
    def __init__(self, args: DictConfig):
        self.data_dir = args.data_dir
        self.img_path = os.path.join(self.data_dir, "images")
        self.numpy_img_path = os.path.join(self.data_dir, "numpy_images")
        self.parquet_path = os.path.join(self.data_dir, "parquet_data")

        self.metadata_file = os.path.join(self.data_dir, "metadata.csv")
        self.image_embed_file = os.path.join(self.data_dir, "embeddings.csv")
        self.save_numpy = args.save_numpy  # Boolean flag to determine operation mode
        self.save_parquet = args.save_parquet
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.img_size = args.img_size
        self.augment = args.augment
        self.normalize = args.normalize
        self.resize = args.resize
        self.train_contrastive = args.train_contrastive
        # Read metadata
        self.metadata = pd.read_csv(self.metadata_file)

        # Check for existing extended metadata
        self.extended_metadata_file = os.path.join(
            self.data_dir, "metadata_extended.csv"
        )
        if os.path.exists(self.extended_metadata_file):
            self.metadata = pd.read_csv(self.extended_metadata_file)
        else:
            os.makedirs(self.numpy_img_path, exist_ok=True)
            os.makedirs(self.parquet_path, exist_ok=True)

        self.setup(args.holdout_ratio, args.seed)

    def setup(
        self, val_size: Optional[float] = 0.2, random_state: Optional[int] = 1337
    ):
        """Prepares the dataset by organizing metadata, mapping image file paths, and reserving train/val indexing."""
        # Reserve train/validation split
        train_metadata = self.metadata[self.metadata["dataset"] == "train"]
        if val_size == 0.0:
            self.metadata["train_index"] = self.metadata["dataset"] == "train"
            self.metadata["val_index"] = False
        else:
            train_index, val_index = train_test_split(
                train_metadata.index,
                test_size=val_size,
                random_state=random_state,
                stratify=train_metadata["sirna_id"],
            )
            self.metadata["train_index"] = self.metadata.index.isin(train_index)
            self.metadata["val_index"] = self.metadata.index.isin(val_index)

        if os.path.exists(self.extended_metadata_file):
            print("Extended metadata already exists. Skipping setup.")
            return

        # Add column for full image paths in metadata
        def construct_image_paths(row: pd.Series) -> list[str]:
            cell_type_batch = row[
                "experiment"
            ]  # Assuming "experiment" includes cell type and batch info
            plate = f"Plate{row['plate']}"
            file_paths = [
                os.path.join(
                    self.img_path,
                    cell_type_batch,
                    plate,
                    f"{row['well']}_s{row['site']}_w{well_num}.png",
                )
                for well_num in range(1, 7)
            ]
            return file_paths

        self.metadata["image_paths"] = self.metadata.apply(
            construct_image_paths, axis=1
        )

        # Ensure all image paths exist
        all_paths = [path for paths in self.metadata["image_paths"] for path in paths]
        missing_paths = [path for path in all_paths if not os.path.exists(path)]
        if missing_paths:
            raise FileNotFoundError(f"Missing image files: {missing_paths}")

        # Save numpy files if enabled
        if self.save_numpy:
            self.save_all_samples_to_npy()
        if self.save_parquet:
            self.save_all_samples_to_parquet()

    def load_sample(self, index: int) -> Tuple[torch.Tensor, int]:
        row = self.metadata.iloc[index]

        if "numpy_path" in row and os.path.exists(row["numpy_path"]):
            # Load from .npy file
            return torch.from_numpy(np.load(row["numpy_path"])).float()
        else:
            # Load and stack from PNG files
            images = []
            for image_path in row["image_paths"]:
                image = Image.open(image_path)
                images.append(np.array(image))

            return torch.from_numpy(np.stack(images, axis=0)).float()  # Shape (6, H, W)

    def site_id_to_label(self, site_id: str) -> str:
        # find the site_id in metadata and return its sirna_id
        return self.metadata[self.metadata["site_id"] == site_id]["sirna_id"].values[0]

    def save_all_samples_to_npy(self):
        """Loads all samples, saves them as .npy files, and updates metadata with numpy file paths."""
        print("Saving samples as numpy files...")
        numpy_paths = []

        for index in range(len(self.metadata)):
            # Check if numpy file already exists to avoid redundant operations
            row = self.metadata.iloc[index]
            cell_type_batch = row["experiment"]
            plate = f"Plate{row['plate']}"
            sample_dir = os.path.join(self.numpy_img_path, cell_type_batch, plate)
            os.makedirs(sample_dir, exist_ok=True)

            numpy_file_path = os.path.join(
                sample_dir, f"{row['well']}_s{row['site']}.npy"
            )
            numpy_paths.append(numpy_file_path)

            if os.path.exists(numpy_file_path):
                continue

            # Load the sample
            sample = self.load_sample(index)

            # Save the sample as a numpy file
            np.save(numpy_file_path, sample.numpy())

        # Add numpy file paths to metadata
        self.metadata["numpy_path"] = numpy_paths

        # Save the extended metadata to a new CSV
        self.metadata.to_csv(self.extended_metadata_file, index=False)

    def save_all_samples_to_parquet(self):
        """Converts images to Parquet format and updates metadata."""
        print("Converting images to Parquet format...")
        parquet_paths = []

        for index, row in self.metadata.iterrows():
            cell_type_batch = row["experiment"]
            plate = f"Plate{row['plate']}"
            filename = f"{cell_type_batch}_{plate}_{row['well']}_s{row['site']}.parquet"
            parquet_file_path = os.path.join(self.parquet_path, filename)

            parquet_paths.append(parquet_file_path)

            if os.path.exists(parquet_file_path):
                continue

            # Load and preprocess images
            images = []
            for image_path in row["image_paths"]:
                image = Image.open(image_path)
                images.append(np.array(image, dtype=np.uint8))

            stacked_images = np.stack(images, axis=0)  # Shape (6, H, W)
            table = pa.Table.from_arrays(
                [pa.array(stacked_images.reshape(-1))], names=["data"]
            )
            pq.write_table(table, parquet_file_path)

        self.metadata["parquet_path"] = parquet_paths
        self.metadata.to_csv(self.extended_metadata_file, index=False)

    def load_sample_from_parquet(self, index: int) -> torch.Tensor:
        """Loads a single sample lazily from Parquet."""
        row = self.metadata.iloc[index]
        parquet_file_path = row["parquet_path"]

        table = pq.read_table(parquet_file_path)
        stacked_images = np.array(table.column("data")).reshape(
            6, self.img_size, self.img_size
        )
        return torch.from_numpy(stacked_images).float()

    def get_train_loader(self) -> DataLoader:
        """Creates a DataLoader for the training dataset.

        Parameters:
            batch_size (int): Batch size for DataLoader.

        Returns:
            DataLoader: Train DataLoader.
        """
        return get_loader(
            metadata=self.metadata[self.metadata["train_index"]],
            use_numpy=self.save_numpy,
            img_size=self.img_size,
            augment=self.augment,
            normalize=self.normalize,
            resize=self.resize,
            split="train",
            batch_size=self.batch_size,
            train_contrastive=self.train_contrastive,
            num_workers=self.num_workers,
            shuffle=True,
        )

    def get_val_loader(self) -> DataLoader:
        """Creates a DataLoader for the validation dataset.

        Parameters:
            batch_size (int): Batch size for DataLoader.

        Returns:
            DataLoader: Validation DataLoader.
        """
        return get_loader(
            metadata=self.metadata[self.metadata["val_index"]],
            use_numpy=self.save_numpy,
            img_size=self.img_size,
            augment=self.augment,
            normalize=self.normalize,
            resize=self.resize,
            split="val",
            batch_size=self.batch_size,
            train_contrastive=self.train_contrastive,
            num_workers=self.num_workers,
            shuffle=False,
        )

    def get_test_loader(self) -> DataLoader:
        """Creates a DataLoader for the test dataset.

        Parameters:
            batch_size (int): Batch size for DataLoader.

        Returns:
            DataLoader: Test DataLoader.
        """
        return get_loader(
            metadata=self.metadata[self.metadata["dataset"] == "test"],
            use_numpy=self.save_numpy,
            img_size=self.img_size,
            augment=self.augment,
            normalize=self.normalize,
            resize=self.resize,
            split="test",
            batch_size=self.batch_size,
            train_contrastive=self.train_contrastive,
            num_workers=self.num_workers,
            shuffle=False,
        )
