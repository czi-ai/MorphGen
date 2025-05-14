import argparse
import glob
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch_fidelity
from dataset import CellDataModule, to_rgb
from diffusers.models import AutoencoderKL
from metrics_utils import calculate_metrics_from_scratch
from models.sit import SiT_models
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from tqdm import tqdm
from train import generate_perturbation_matched_samples
from utils import load_encoders

# write a dummy custom dataset


class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def find_generated_files_by_perturbation(generated_path, perturbation_id):
    """
    Find all generated numpy files for a specific perturbation ID.

    Args:
        generated_path: Path to the directory containing generated data
        perturbation_id: Perturbation ID to filter by

    Returns:
        List of file paths matching the perturbation
    """
    pert_folder = f"p{perturbation_id}"
    pert_path = os.path.join(generated_path, pert_folder)

    if not os.path.exists(pert_path):
        return []

    # Find all .npy files in the perturbation folder
    npy_files = glob.glob(os.path.join(pert_path, "*.npy"))
    return npy_files


def load_numpy_files(file_paths, max_samples):
    """
    Load a random subset of numpy files into a torch tensor.

    Args:
        file_paths: List of numpy file paths to load
        max_samples: Maximum number of samples to load

    Returns:
        Torch tensor containing the loaded data
    """
    # Randomly sample file paths if there are more than max_samples
    if len(file_paths) > max_samples:
        file_paths = random.sample(file_paths, max_samples)

    # Load the numpy files
    data = []
    for file_path in tqdm(file_paths, desc="Loading numpy files"):
        try:
            img = np.load(file_path)
            data.append(torch.from_numpy(img).float())
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    # Stack into a single tensor
    return torch.stack(data) if data else None


def create_cell_type_1_metadata(num_samples=500, perturbation_id=1138):
    """
    Creates a perturbation metadata list with all cell types set to 1.

    Args:
        num_samples: Number of metadata entries to create
        perturbation_id: The perturbation ID to use for all entries

    Returns:
        List of metadata dictionaries with cell_type_id set to 1
    """
    perturbation_metadata = []

    for i in range(num_samples):
        metadata_entry = {
            "perturbation_id": perturbation_id,
            "cell_type_id": 1,  # All cell types set to 1 as requested
            "is_generated": False,  # This is typically False for real data
        }
        perturbation_metadata.append(metadata_entry)

    print(f"Created perturbation metadata with {len(perturbation_metadata)} entries")
    print(f"All entries have cell_type_id set to 1")

    return perturbation_metadata


if __name__ == "__main__":
    seed_everything(1337)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load yaml file
    filename = "diffusion_sit_full.yaml"
    generated_path = "/mnt/pvc/REPA/fulltrain_model_74_all_perts_NEW/numpy_data"
    # Example numpy path: generated_path/p<pid>/p<pid>_c<c_id>_sample<sample_id>.npy
    # load yaml
    config = OmegaConf.load(filename)
    datamodule = CellDataModule(config)

    ckpt = torch.load(
        "/mnt/pvc/REPA/exps/Plain-ophenomdeneme-b-enc8-in512/checkpoints/min_FID_75.060546875.pt",
        map_location="cpu",
        weights_only=False,
    )
    enc_type = "openphenom-vit-b"
    resolution = 512
    latent_size = resolution // 8
    encoders, encoder_types, architectures = load_encoders(enc_type, "cuda", 512)
    z_dims = [encoder.embed_dim for encoder in encoders] if enc_type != "None" else [0]
    block_kwargs = {"fused_attn": True, "qk_norm": False}
    model = SiT_models["SiT-XL/2"](
        input_size=latent_size,
        num_classes=1139,
        use_cfg=True,
        z_dims=z_dims,
        encoder_depth=8,
        in_channels=24,
        **block_kwargs,
    )
    model.load_state_dict(ckpt["model"])
    model = model.cuda()
    model.eval()
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-mse").to(device)
    latents_scale = (
        torch.tensor([0.18215, 0.18215, 0.18215, 0.18215]).view(1, 4, 1, 1).to(device)
    )
    latents_bias = torch.tensor([0.0, 0.0, 0.0, 0.0]).view(1, 4, 1, 1).to(device)
    path_type = "linear"

    # Sample 4 random perturbation IDs out of 1138
    all_perturbation_ids = list(range(1, 1139))  # 1 to 1138
    sampled_perturbation_ids = random.sample(all_perturbation_ids, 4)
    sampled_perturbation_ids = [1138, 1137, 1108, 1124]
    print(f"Sampled perturbation IDs: {sampled_perturbation_ids}")

    NUM_SAMPLES = 500
    # Iterate through each perturbation ID and calculate metrics
    results = []

    for pert_id in sampled_perturbation_ids:
        print(f"\n\n{'='*80}")
        print(f"Processing perturbation ID: {pert_id}")
        print(f"{'='*80}")

        # Filter real images using CellDataModule
        real_filtered_dataset = datamodule.filter_samples(
            perturbation_id=pert_id, cell_type_id=1
        )

        if real_filtered_dataset is None or len(real_filtered_dataset) == 0:
            print(f"No real data found for perturbation ID {pert_id}")
            continue

        # Get real images
        real_images = [
            real_filtered_dataset[i][0] for i in range(len(real_filtered_dataset))
        ]
        print(f"Found {len(real_images)} real images for perturbation ID {pert_id}")

        # If we have fewer than NUM_SAMPLES real images, randomly duplicate existing ones
        if len(real_images) < NUM_SAMPLES:
            print(
                f"Only {len(real_images)} real samples available, duplicating to reach {NUM_SAMPLES}"
            )
            additional_samples_needed = NUM_SAMPLES - len(real_images)
            # Randomly sample with replacement from existing real images
            duplicated_samples = [
                random.choice(real_images) for _ in range(additional_samples_needed)
            ]
            real_images.extend(duplicated_samples)
        # If we have more than NUM_SAMPLES, randomly sample from them
        elif len(real_images) > NUM_SAMPLES:
            indices = random.sample(range(len(real_images)), NUM_SAMPLES)
            real_images = [real_images[i] for i in indices]
            print(
                f"Sampled {NUM_SAMPLES} real images from {len(real_filtered_dataset)} total"
            )
        else:
            print(f"Using all {len(real_images)} available real images")

        # Convert to tensor
        real_images_tensor = torch.stack(real_images)

        # Find all generated files for this perturbation
        # generated_files = find_generated_files_by_perturbation(generated_path, pert_id)
        # print(
        #     f"Found {len(generated_files)} generated files for perturbation ID {pert_id}"
        # )

        # if not generated_files:
        #     print(f"No generated data found for perturbation ID {pert_id}")
        #     continue

        # # Load generated images (sample up to NUM_SAMPLES)
        # generated_images_tensor = load_numpy_files(
        #     generated_files, max_samples=NUM_SAMPLES
        # )

        # if generated_images_tensor is None:
        #     print(f"Failed to load generated images for perturbation ID {pert_id}")
        #     continue

        generated_images_tensor = []
        with torch.no_grad():
            batch_size = 8
            perturbation_metadata = create_cell_type_1_metadata(
                num_samples=batch_size, perturbation_id=pert_id
            )
            # make the below for loop tqdm

            for i in tqdm(
                range(NUM_SAMPLES // batch_size),
                desc=f"Generating images for perturbation ID {pert_id}",
            ):
                generated_images_tensor_batch, gen_images_metadata = (
                    generate_perturbation_matched_samples(
                        model,
                        pert_id,
                        perturbation_metadata,
                        vae,
                        latent_size,
                        resolution,
                        latents_bias,
                        latents_scale,
                        path_type,
                        device,
                    )
                )
                generated_images_tensor.append(generated_images_tensor_batch)
        generated_images_tensor = torch.cat(generated_images_tensor, dim=0)
        print(f"Calculating metrics for perturbation ID {pert_id}")
        print(f"Real images shape: {real_images_tensor.shape}")
        print(f"Generated images shape: {generated_images_tensor.shape}")

        # Convert images to RGB format
        real_images_tensor = torch.stack(
            [to_rgb(img.cpu()[None]).squeeze(0) for img in real_images_tensor]
        )
        generated_images_tensor = torch.stack(
            [to_rgb(img.cpu()[None]).squeeze(0) for img in generated_images_tensor]
        )
        real_uint8 = (real_images_tensor * 255).to(torch.uint8)
        fake_uint8 = (generated_images_tensor * 255).to(torch.uint8)

        # Create datasets
        real_images_dataset = CustomDataset(real_uint8)
        generated_images_dataset = CustomDataset(fake_uint8)

        # Calculate metrics
        metrics = torch_fidelity.calculate_metrics(
            input1=real_images_dataset,
            input2=generated_images_dataset,
            cuda=True,
            fid=True,
            kid=True,
            kid_subset_size=100,
            kid_subsets=100,
        )
        fid = metrics["frechet_inception_distance"]
        kid_mean = metrics["kernel_inception_distance_mean"]
        kid_std = metrics["kernel_inception_distance_std"]

        print(f"Perturbation ID: {pert_id}")
        print(f"FID: {fid:.4f}")
        print(f"KID: {kid_mean:.4f} ± {kid_std:.4f}")

        # Save results
        results.append(
            {
                "perturbation_id": pert_id,
                "num_real": len(real_images_tensor),
                "num_generated": len(generated_images_tensor),
                "fid": fid,
                "kid_mean": kid_mean,
                "kid_std": kid_std,
            }
        )

    # Create a DataFrame and save results to CSV
    results_df = pd.DataFrame(results)
    output_file = "perturbation_type_metrics_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")

    # Print a summary table
    print("\nSummary of Perturbation Metrics:")
    print(results_df.to_string(index=False))
