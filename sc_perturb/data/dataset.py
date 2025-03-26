from typing import Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from data.data_utils import to_rgb, vectorized_convert_tensor_to_rgb


class RandomExactRotation:
    def __init__(self, angles, p=0.5):
        self.angles = angles  # List of exact angles (e.g., [90, 180, 270])
        self.p = p  # Probability of applying the rotation

    def __call__(self, img):
        if np.random.rand() < self.p:  # Apply with probability p
            angle = int(np.random.choice(self.angles))
            return TF.rotate(img, angle)
        return img  # Return the original image if not applied


class CustomTransform:
    """Class for scaling, resizing, augmenting, and normalizing input images."""

    def __init__(
        self,
        augment: Optional[bool] = False,
        normalize: Optional[bool] = False,
        img_size: Optional[Tuple[int, int]] = (512, 512),
        reduce_channels: Optional[bool] = False,
    ):
        """Initialize the CustomTransform instance.

        Args:
            augment (bool, optional): Whether to apply augmentation (random flips, rotations). Defaults to False.
            normalize (bool, optional): Whether to normalize the input image. Defaults to False.
            img_size (Tuple[int, int], optional): Target image size. Defaults to (512, 512).
        """
        self.augment = augment
        self.normalize = normalize
        self.resize_shape = img_size
        self.reduce_channels = reduce_channels

    def self_standardize(self, X: torch.Tensor) -> torch.Tensor:
        """Apply channel-wise self-standardization to the input image.

        Args:
            X (torch.Tensor): Input image tensor (C, H, W).

        Returns:
            torch.Tensor: Standardized image tensor.
        """
        # Compute mean and std for each channel
        mean = X.mean(dim=(1, 2), keepdim=True)  # Compute mean per channel
        std = (
            X.std(dim=(1, 2), keepdim=True) + 1e-6
        )  # Compute std per channel, add epsilon to avoid division by zero

        # Standardize the image (subtract mean and divide by std for each channel)
        X = (X - mean) / std
        return X

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """Apply the transformations to the input image.

        Args:
            X (torch.Tensor): Input image tensor (C, H, W).

        Returns:
            torch.Tensor: Transformed image tensor.
        """
        # Resize the input image to the target size
        t = [T.Resize(self.resize_shape, interpolation=Image.BICUBIC)]

        # Perform augmentation steps
        # adjust p such that (1-p)^3 = 0.5
        if self.augment:
            t.append(T.RandomHorizontalFlip(p=0.2))  # Horizontal flip
            t.append(T.RandomVerticalFlip(p=0.2))  # Vertical flip
            t.append(
                RandomExactRotation(angles=[90, 180, 270], p=0.2)
            )  # 90 degree rotations

        # Compose the transformations
        transform = T.Compose(t)

        # Apply resizing and augmentations (if any)
        if not self.reduce_channels:
            X /= 255.0  # Normalize to [0, 1] range
        X = transform(X)
        # Perform self-standardization
        if self.normalize:
            X = self.self_standardize(X)

        return X


class CellDataset(Dataset):
    def __init__(
        self,
        metadata: pd.DataFrame,
        img_size: Optional[Tuple[int, int]] = (224, 224),
        resize: Optional[Tuple[int, int]] = (224, 224),
        reduce_channels: Optional[bool] = False,
        augment: Optional[bool] = False,
        normalize: Optional[bool] = False,
        use_numpy: Optional[bool] = True,
        use_parquet: Optional[bool] = True,
        split: Optional[str] = "train",
    ):
        self.metadata = metadata
        self.image_paths = metadata["image_paths"].values
        self.sirna_ids = metadata["sirna_id"].values
        self.cell_types = metadata["cell_type"].values
        # convert cell_types to labels
        self.cell_type_to_label = {
            "HEPG2": 0,
            "HUVEC": 1,
            "RPE": 2,
            "U2OS": 3,
        }
        self.cell_types = [
            self.cell_type_to_label[cell_type] for cell_type in self.cell_types
        ]
        self.use_numpy = use_numpy
        self.use_parquet = use_parquet
        self.img_size = img_size
        self.augment = augment
        self.normalize = normalize
        self.resize = resize
        self.reduce_channels = reduce_channels

        if use_numpy:
            self.numpy_paths = metadata["numpy_path"].values
        if use_parquet:
            self.parquet_paths = metadata["parquet_path"].values

        # to tensor transform
        # self.transform = trn.Compose([
        #     trn.ToTensor(),
        #     trn.Normalize(mean=[0.5], std=[0.5])
        # ])
        if split == "train":
            self.transform = CustomTransform(
                augment=augment,
                normalize=normalize,
                img_size=self.resize,
                reduce_channels=reduce_channels,
            )
        else:
            self.transform = CustomTransform(
                augment=False,
                normalize=normalize,
                img_size=self.resize,
                reduce_channels=reduce_channels,
            )

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # row = self.metadata.iloc[idx]
        if self.use_parquet:
            # Load from .parquet file
            # table = pq.read_table(self.parquet_paths[idx])
            # sample = np.array(table.column("data")).reshape(6, self.img_size, self.img_size)
            with pa.memory_map(self.parquet_paths[idx], "r") as source:
                table = pq.read_table(source)
                sample = np.array(table.column("data")).reshape(6, *self.img_size)

        elif self.use_numpy:
            # Load from .npy file
            sample = np.load(self.numpy_paths[idx], mmap_mode="r")
            sample = np.copy(sample)
        else:
            # Load and stack from PNG files
            images = []
            for image_path in eval(self.image_paths[idx]):
                image = Image.open(image_path)
                images.append(np.array(image))
            sample = np.stack(images, axis=0)  # Shape (6, H, W)
        sample = torch.from_numpy(sample).float()
        if self.reduce_channels:
            sample = to_rgb(sample.unsqueeze(0))[0]
        # sample = torch.from_numpy(sample).float()
        sample = self.transform(sample)
        y = torch.tensor(self.sirna_ids[idx], dtype=torch.long)
        cell_type = torch.tensor(self.cell_types[idx], dtype=torch.long)
        sample_dict = {
            "image": sample,
            "sirna_id": y,
            "cell_type": cell_type,
        }
        return sample, y  # , cell_type
