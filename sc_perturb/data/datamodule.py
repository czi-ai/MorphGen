import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from data.dataset import CellDataset
from omegaconf import DictConfig
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader


class CellDataModule:
    def __init__(self, args: DictConfig):
        self.data_dir = args.data_dir
        self.img_path = os.path.join(self.data_dir, "images")
        self.numpy_img_path = os.path.join(self.data_dir, "numpy_images")
        self.metadata_file = os.path.join(self.data_dir, "metadata.csv")
        self.image_embed_file = os.path.join(self.data_dir, "embeddings.csv")
        self.save_numpy = args.save_numpy  # Boolean flag to determine operation mode
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.img_size = args.model.img_size
        self.augment = args.augment
        self.normalize = args.normalize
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
            self.save_all_samples()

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

    def save_all_samples(self):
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

            if os.path.exists(numpy_file_path):
                numpy_paths.append(numpy_file_path)
                continue

            # Load the sample
            sample = self.load_sample(index)

            # Save the sample as a numpy file
            np.save(numpy_file_path, sample.numpy())
            numpy_paths.append(numpy_file_path)

        # Add numpy file paths to metadata
        self.metadata["numpy_path"] = numpy_paths

        # Save the extended metadata to a new CSV
        self.metadata.to_csv(self.extended_metadata_file, index=False)

    def get_train_loader(self) -> DataLoader:
        """Creates a DataLoader for the training dataset.

        Parameters:
            batch_size (int): Batch size for DataLoader.

        Returns:
            DataLoader: Train DataLoader.
        """
        train_metadata = self.metadata[self.metadata["train_index"]]
        train_dataset = CellDataset(
            train_metadata,
            use_numpy=self.save_numpy,
            img_size=self.img_size,
            augment=self.augment,
            normalize=self.normalize,
            split="train",
        )
        return DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            # persistent_workers=True,
            # prefetch_factor=4,
        )

    def get_val_loader(self) -> DataLoader:
        """Creates a DataLoader for the validation dataset.

        Parameters:
            batch_size (int): Batch size for DataLoader.

        Returns:
            DataLoader: Validation DataLoader.
        """
        val_metadata = self.metadata[self.metadata["val_index"]]
        val_dataset = CellDataset(
            val_metadata,
            use_numpy=self.save_numpy,
            img_size=self.img_size,
            normalize=self.normalize,
            augment=self.augment,
            split="val",
        )
        return DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            # persistent_workers=True,
            # prefetch_factor=4,
        )

    def get_test_loader(self) -> DataLoader:
        """Creates a DataLoader for the test dataset.

        Parameters:
            batch_size (int): Batch size for DataLoader.

        Returns:
            DataLoader: Test DataLoader.
        """
        test_metadata = self.metadata[self.metadata["dataset"] == "test"]
        test_dataset = CellDataset(
            test_metadata,
            use_numpy=self.save_numpy,
            img_size=self.img_size,
            normalize=self.normalize,
            augment=self.augment,
            split="test",
        )
        return DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            # persistent_workers=True,
            # prefetch_factor=4,
        )
