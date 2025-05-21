import argparse
import copy
import json
import logging
import math
import os
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import wandb
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from dataset import CellDataModule, to_rgb
from diffusers.models import AutoencoderKL
from loss import SILoss
from metrics_utils import calculate_metrics_from_scratch
from models.sit import SiT_models
from samplers import euler_maruyama_sampler, euler_sampler
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Normalize
from torchvision.utils import make_grid
from tqdm.auto import tqdm
from utils import load_encoders

logger = get_logger(__name__)
CLIP_DEFAULT_MEAN = (0.481455, 0.457827, 0.408211)
CLIP_DEFAULT_STD = (0.26863, 0.261303, 0.275777)


def preprocess_before_vae(x, resolution):
    """Preprocess images before encoding with VAE."""
    x = torch.nn.functional.interpolate(x, resolution, mode="bicubic")
    return x


def preprocess_raw_image(x, enc_type):
    """Preprocess raw images for a specific encoder type."""
    resolution = x.shape[-1]
    if "clip" in enc_type:
        x = (x + 1) / 2
        x = torch.nn.functional.interpolate(
            x, 224 * (resolution // 256), mode="bicubic"
        )
        x = Normalize(CLIP_DEFAULT_MEAN, CLIP_DEFAULT_STD)(x)
    elif "mocov3" in enc_type or "mae" in enc_type:
        x = (x + 1) / 2
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
    elif "dinov2" in enc_type:
        x = (x + 1) / 2
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        x = torch.nn.functional.interpolate(
            x, 224 * (resolution // 256), mode="bicubic"
        )
    elif "dinov1" in enc_type:
        x = (x + 1) / 2
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
    elif "jepa" in enc_type:
        x = (x + 1) / 2
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        x = torch.nn.functional.interpolate(
            x, 224 * (resolution // 256), mode="bicubic"
        )
    elif "openphenom" in enc_type:
        x = (x + 1) / 2
    return x


def array2grid(x):
    """Convert a batch of images to a grid for visualization."""
    nrow = round(math.sqrt(x.size(0)))
    x = make_grid(x.clamp(0, 1), nrow=nrow, value_range=(0, 1))
    x = (
        x.mul(255)
        .add_(0.5)
        .clamp_(0, 255)
        .permute(1, 2, 0)
        .to("cpu", torch.uint8)
        .numpy()
    )
    return x


def sample_posterior(moments, latents_scale, latents_bias=None):
    """Sample from the posterior distribution."""
    if latents_bias is None:
        latents_bias = torch.tensor([0, 0, 0, 0]).view(1, 4, 1, 1).to(moments.device)

    device = moments.device
    mean, std = torch.chunk(moments, 2, dim=1)
    z = mean + std * torch.randn_like(mean)
    z = z * latents_scale + latents_bias
    return z


def sample_posterior_2(mean, std, latents_scale, latents_bias=None):
    """Sample from the posterior distribution with separate mean and std."""
    if latents_bias is None:
        latents_bias = torch.tensor([0, 0, 0, 0]).view(1, 4, 1, 1).to(mean.device)

    device = mean.device
    z = mean + std * torch.randn_like(mean)
    z = z * latents_scale + latents_bias
    return z


def update_ema(ema_model, model, accelerator, decay=0.9999):
    """Update Exponential Moving Average model weights."""
    # Get parameters from both models
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    # Find common keys that exist in both models
    common_keys = set(ema_params.keys()).intersection(set(model_params.keys()))

    # Update only the parameters that exist in both models
    for k in common_keys:
        ema_param = ema_params[k]
        model_param = model_params[k]
        ema_param.data.mul_(decay).add_(model_param.data, alpha=1 - decay)


def create_logger(logging_dir):
    """Create a logger that writes to a log file and stdout."""
    logging.basicConfig(
        level=logging.INFO,
        format="[\x1b[34m%(asctime)s\x1b[0m] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"{logging_dir}/log.txt"),
        ],
    )
    logger = logging.getLogger(__name__)
    return logger


def requires_grad(model, flag=True):
    """Set requires_grad flag for all parameters in a model."""
    for p in model.parameters():
        p.requires_grad = flag


def prepare_ground_truth_samples(
    train_dataloader,
    class_ids,
    cell_type_ids,
    device,
    resolution,
    latent_size,
    vae,
    logger,
    accelerator=None,
):
    """
    Prepares ground truth samples for visualization during training.
    """
    latents_scale = (
        torch.tensor([0.18215, 0.18215, 0.18215, 0.18215]).view(1, 4, 1, 1).to(device)
    )
    latents_bias = torch.tensor([0, 0, 0, 0]).view(1, 4, 1, 1).to(device)
    sample_idx = 0
    sample_cell_type = cell_type_ids[0].item()
    class_to_sample = class_ids[0].item()
    found = False

    # Search for a batch containing the desired class and cell type
    for i, batch in enumerate(train_dataloader):
        x, y = batch
        for j in range(len(y)):
            if (
                y[j]["class_id"].item() == class_to_sample
                and y[j]["cell_type_id"].item() == sample_cell_type
            ):
                sample_idx = j
                found = True
                break
        if found:
            break

    # If found, process and encode the sample
    if found:
        if logger:
            logger.info(
                f"Found sample with class ID {class_to_sample} and cell type ID {sample_cell_type}"
            )
        x_sample = x[sample_idx : sample_idx + 1]
        if accelerator:
            x_sample = accelerator.gather(x_sample)
        x_sample = preprocess_before_vae(x_sample, resolution)
        x_sample = x_sample.to(device)

        # Encode with VAE
        with torch.no_grad():
            gt_xs = vae.encode(x_sample).latent_dist.sample()
            gt_xs = gt_xs * latents_scale + latents_bias

        return gt_xs, sample_idx
    else:
        if logger:
            logger.warning(
                f"Could not find sample with class ID {class_to_sample} and cell type ID {sample_cell_type}"
            )
        return None, None


def generate_and_process_samples(
    model,
    noise,
    class_ids,
    cell_type_ids,
    vae,
    latent_size,
    resolution,
    latents_bias,
    latents_scale,
    path_type,
    C,
    device,
    heun=False,
):
    """
    Generates samples using the diffusion model and processes them through the VAE decoder.
    """
    samples = euler_maruyama_sampler(
        model,
        noise,
        class_ids,
        chs=None,
        cts=cell_type_ids,
        num_steps=50,
        cfg_scale=0.0,
        guidance_low=0,
        guidance_high=1,
        path_type=path_type,
        heun=heun,
    ).to(torch.float32)
    B, Ch, H, W = samples.shape
    samples = samples.view(B * C, 4, latent_size, latent_size)
    samples = vae.decode((samples - latents_bias) / latents_scale).sample
    samples = samples.mean(dim=1, keepdim=True)
    samples = samples.view(B, C, resolution, resolution)
    samples = (samples + 1) / 2
    samples = samples.clamp(0, 1)
    return samples


def generate_and_process_samples_multi_celltype(
    model,
    noise,
    class_ids,
    cell_type_ids_list,
    vae,
    latent_size,
    resolution,
    latents_bias,
    latents_scale,
    path_type,
    C,
    device,
    heun=False,
):
    """
    Generates samples for a single class across multiple cell types using the diffusion model.
    """
    num_cell_types = len(cell_type_ids_list)
    B = noise.shape[0]
    all_samples = []

    for cell_type_ids in cell_type_ids_list:
        # Repeat the same noise and class IDs for this cell type
        cell_type_tensor = torch.tensor([cell_type_ids] * B, device=device)

        # Generate samples for this cell type
        samples = euler_maruyama_sampler(
            model,
            noise,
            class_ids,
            chs=None,
            cts=cell_type_tensor,
            num_steps=50,
            cfg_scale=0.0,
            guidance_low=0,
            guidance_high=1,
            path_type=path_type,
            heun=heun,
        ).to(torch.float32)

        # Process through VAE
        samples_processed = process_latents_through_vae(
            samples, vae, latent_size, resolution, latents_bias, latents_scale, C
        )

        all_samples.append(samples_processed)

    # Stack along a new dimension to get [num_cell_types, B, C, H, W]
    return torch.stack(all_samples)


def process_latents_through_vae(
    latents, vae, latent_size, resolution, latents_bias, latents_scale, C
):
    """
    Process latent representations through VAE decoder.
    """
    B = latents.shape[0]
    latents_reshaped = latents.view(B * C, 4, latent_size, latent_size)
    samples = vae.decode((latents_reshaped - latents_bias) / latents_scale).sample
    samples = samples.mean(dim=1, keepdim=True)
    samples = samples.view(B, C, resolution, resolution)
    samples = (samples + 1) / 2
    samples = samples.clamp(0, 1)
    return samples


def process_perturbation_samples(
    data_module,
    perturbation_id,
    num_samples=100,
    device=None,
    accelerator=None,
    cell_type=None,
):
    """
    Filter the dataset for a specific perturbation and ensure exactly num_samples are returned.
    """
    filtered_dataset = data_module.filter_samples(
        perturbation_id=perturbation_id, cell_type_id=cell_type
    )
    # Filter samples with the specified perturbation ID
    perturbation_samples = []
    metadata = []

    for i in range(len(filtered_dataset)):
        sample, y, ct = filtered_dataset[i]
        perturbation_samples.append(sample)
        metadata.append({"perturbation_id": y, "cell_type_id": ct})

    if len(perturbation_samples) == 0:
        return None, None

    # Handle case with fewer samples than requested
    if len(perturbation_samples) < num_samples:
        # Randomly repeat samples to reach num_samples
        indices = np.random.choice(
            len(perturbation_samples),
            num_samples - len(perturbation_samples),
            replace=True,
        )
        additional_samples = [perturbation_samples[i] for i in indices]
        additional_metadata = [metadata[i] for i in indices]
        perturbation_samples.extend(additional_samples)
        metadata.extend(additional_metadata)

    # Handle case with more samples than requested
    elif len(perturbation_samples) > num_samples:
        # Randomly select num_samples
        indices = np.random.choice(
            len(perturbation_samples), num_samples, replace=False
        )
        perturbation_samples = [perturbation_samples[i] for i in indices]
        metadata = [metadata[i] for i in indices]

    # Convert to tensor
    samples_tensor = torch.stack(perturbation_samples).to(device)

    return samples_tensor, metadata


def generate_perturbation_matched_samples(
    model,
    perturbation_id,
    metadata,
    vae,
    latent_size,
    resolution,
    latents_bias,
    latents_scale,
    path_type,
    device,
    num_steps=50,
    cfg_scale=4.0,
    guidance_low=0.0,
    guidance_high=1.0,
):
    """
    Generate samples for a specific perturbation ID that match the cell type distribution in metadata.
    """
    if not metadata or len(metadata) == 0:
        print(f"No metadata available for perturbation {perturbation_id}")
        return None, None

    num_samples = len(metadata)
    cell_type_counts = {}

    # Count occurrences of each cell type
    for meta in metadata:
        cell_type = meta["cell_type_id"]
        if cell_type not in cell_type_counts:
            cell_type_counts[cell_type] = 0
        cell_type_counts[cell_type] += 1

    # Generate samples for each cell type according to counts
    all_samples = []
    all_meta = []

    for cell_type, count in cell_type_counts.items():
        # Create noise for this batch
        noise = torch.randn(
            count, 24, latent_size, latent_size, device=device, dtype=torch.float32
        )

        # Set up conditioning
        class_ids = torch.tensor([perturbation_id] * count, device=device)
        cell_type_ids = torch.tensor([cell_type] * count, device=device)

        # Generate samples using Euler-Maruyama sampler
        latents = euler_maruyama_sampler(
            model,
            noise,
            class_ids,
            cts=cell_type_ids,
            num_steps=num_steps,
            cfg_scale=0.0,
            guidance_low=guidance_low,
            guidance_high=guidance_high,
            path_type=path_type,
        )
        # Process through VAE
        samples = process_latents_through_vae(
            latents, vae, latent_size, resolution, latents_bias, latents_scale, C=6
        )
        all_samples.append(samples)

        # Create metadata for generated samples
        for i in range(count):
            meta = {
                "perturbation_id": perturbation_id,
                "cell_type_id": cell_type,
                "is_generated": True,
            }
            all_meta.append(meta)

    # Concatenate all samples
    if all_samples:
        combined_samples = torch.cat(all_samples, dim=0)
        return combined_samples, all_meta
    else:
        return None, None


def metadata_match(perturbation_metadata, generation_metadata):
    """
    Compare cell type distribution between original and generated metadata
    """
    cell_type_counts_pert = {}
    cell_type_counts_gen = {}

    # Count cell types in perturbation metadata
    for meta in perturbation_metadata:
        cell_type = meta["cell_type_id"]
        if cell_type not in cell_type_counts_pert:
            cell_type_counts_pert[cell_type] = 0
        cell_type_counts_pert[cell_type] += 1

    # Count cell types in generation metadata
    for meta in generation_metadata:
        cell_type = meta["cell_type_id"]
        if cell_type not in cell_type_counts_gen:
            cell_type_counts_gen[cell_type] = 0
        cell_type_counts_gen[cell_type] += 1

    # Compare distributions
    all_cell_types = set(
        list(cell_type_counts_pert.keys()) + list(cell_type_counts_gen.keys())
    )
    total_pert = len(perturbation_metadata)
    total_gen = len(generation_metadata)

    mismatch = 0
    for cell_type in all_cell_types:
        pert_count = cell_type_counts_pert.get(cell_type, 0)
        gen_count = cell_type_counts_gen.get(cell_type, 0)

        pert_frac = pert_count / total_pert if total_pert > 0 else 0
        gen_frac = gen_count / total_gen if total_gen > 0 else 0

        mismatch += abs(pert_frac - gen_frac)

    match_score = 1.0 - (mismatch / 2.0)  # Normalize to [0, 1]
    return match_score, cell_type_counts_pert, cell_type_counts_gen


def calculate_metrics(
    perturbation_samples,
    perturbation_metadata,
    generated_samples,
    generation_metadata,
    feature_extractor,
):
    """
    Calculate comparison metrics between real and generated samples
    """
    # Extract features for real and generated samples
    with torch.no_grad():
        features_real = feature_extractor(perturbation_samples)
        features_gen = feature_extractor(generated_samples)

    # Calculate FID score
    mean_real = features_real.mean(dim=0)
    cov_real = torch.cov(features_real.T)

    mean_gen = features_gen.mean(dim=0)
    cov_gen = torch.cov(features_gen.T)

    # Calculate squared Wasserstein distance (simplified FID)
    diff_means = torch.sum((mean_real - mean_gen) ** 2)

    # Matrix square root calculation for covariance matrices (approximate)
    sqrt_cov_prod = torch.matrix_power(torch.matmul(cov_real, cov_gen), 0.5)
    trace_term = torch.trace(cov_real + cov_gen - 2 * sqrt_cov_prod)

    fid = diff_means + trace_term

    # Calculate metadata match score
    match_score, cell_counts_real, cell_counts_gen = metadata_match(
        perturbation_metadata, generation_metadata
    )

    return {
        "fid": fid.item(),
        "match_score": match_score,
        "cell_counts_real": cell_counts_real,
        "cell_counts_gen": cell_counts_gen,
    }


def main(args):
    # set accelerator
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    # For FID-based checkpointing on the main process
    min_recorded_avg_fid = float("inf")  # Changed from min_recorded_fid

    if accelerator.is_main_process:
        os.makedirs(
            args.output_dir, exist_ok=True
        )  # Make results folder (holds all experiment subfolders)
        save_dir = os.path.join(args.output_dir, args.exp_name)
        os.makedirs(save_dir, exist_ok=True)
        args_dict = vars(args)
        # Save to a JSON file
        json_dir = os.path.join(save_dir, "args.json")
        with open(json_dir, "w") as f:
            json.dump(args_dict, f, indent=4)
        checkpoint_dir = f"{save_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory created at {save_dir}")
    device = accelerator.device
    if torch.backends.mps.is_available():
        accelerator.native_amp = False
    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index)

    # Create model:
    assert (
        args.resolution % 8 == 0
    ), "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.resolution // 8

    if args.enc_type != None:
        encoders, encoder_types, architectures = load_encoders(
            args.enc_type, device, args.resolution
        )
    else:
        raise NotImplementedError()
    z_dims = (
        [encoder.embed_dim for encoder in encoders] if args.enc_type != "None" else [0]
    )
    block_kwargs = {"fused_attn": args.fused_attn, "qk_norm": args.qk_norm}
    model = SiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        use_cfg=(args.cfg_prob > 0),
        z_dims=z_dims,
        encoder_depth=args.encoder_depth,
        in_channels=args.in_channels,
        **block_kwargs,
    )

    model = model.to(device)
    ema = deepcopy(model).to(
        device
    )  # Create an EMA of the model for use after training
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-mse").to(device)
    requires_grad(ema, False)

    latents_scale = (
        torch.tensor([0.18215, 0.18215, 0.18215, 0.18215]).view(1, 4, 1, 1).to(device)
    )
    latents_bias = torch.tensor([0.0, 0.0, 0.0, 0.0]).view(1, 4, 1, 1).to(device)

    # create loss function
    loss_fn = SILoss(
        prediction=args.prediction,
        path_type=args.path_type,
        encoders=encoders,
        accelerator=accelerator,
        latents_scale=latents_scale,
        latents_bias=latents_bias,
        weighting=args.weighting,
    )
    if accelerator.is_main_process:
        logger.info(f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Setup data:
    from omegaconf import OmegaConf

    # load yaml
    config = OmegaConf.load("./cfgs/diffusion_sit_full.yaml")
    datamodule = CellDataModule(config)

    local_batch_size = int(args.batch_size // accelerator.num_processes)
    train_dataloader = datamodule.get_train_loader()
    if accelerator.is_main_process:
        logger.info(
            f"Dataset contains {len(train_dataloader.dataset):,} images ({args.data_dir})"
        )

    # Prepare models for training:
    update_ema(
        ema, model, accelerator, decay=0
    )  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode

    # resume:
    global_step = 0
    if args.resume_step > 0:
        ckpt_name = str(args.resume_step).zfill(7) + ".pt"
        ckpt = torch.load(
            f"{os.path.join(args.output_dir, args.exp_name)}/checkpoints/{ckpt_name}",
            map_location="cpu",
        )
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["opt"])
        global_step = ckpt["steps"]
    ##########################################################################################
    # ckpt = torch.load(
    #     "/mnt/pvc/REPA/exps/Plain-ophenomdeneme-b-enc8-in512/checkpoints/min_FID_75.060546875.pt",
    #     map_location="cpu",
    #     weights_only=False,
    # )
    # model.load_state_dict(ckpt["model"])
    # ema.load_state_dict(ckpt["ema"])
    # optimizer.load_state_dict(ckpt["opt"])
    # global_step = ckpt["steps"]
    ##########################################################################################
    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    if accelerator.is_main_process:
        tracker_config = vars(copy.deepcopy(args))
        accelerator.init_trackers(
            project_name="REPA",
            config=tracker_config,
            init_kwargs={"wandb": {"name": f"{args.exp_name}"}},
        )

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    # Labels to condition the model with (feel free to change):

    sample_batch_size = 1
    # Define selected perturbations for each process - do this early
    selected_perturbations = [1138, 1137, 1108, 1124, 375, 25, 1107, 966]
    process_index = accelerator.process_index
    selected_perturbation = selected_perturbations[
        process_index % len(selected_perturbations)
    ]

    # Define the fixed cell type ID
    fixed_cell_type = 1

    # Get ground truth samples corresponding to the selected perturbation and cell type if possible
    gt_found = False
    for batch_idx, (x, y, ct) in enumerate(train_dataloader):
        for i in range(len(y)):
            if y[i] == selected_perturbation and ct[i] == fixed_cell_type:
                gt_raw_images = x[i : i + 1]
                with torch.no_grad():
                    B, C, H, W = gt_raw_images.shape
                    gt_raw_images = gt_raw_images.view(B * C, 1, H, W)
                    gt_raw_images = gt_raw_images.repeat(
                        1, 3, 1, 1
                    )  # B*6 x 3 x 512 x 512
                    gt_raw_images = gt_raw_images * 2 - 1
                    gt_xs = vae.encode(gt_raw_images).latent_dist
                    gt_xs = sample_posterior_2(
                        gt_xs.mean, gt_xs.std, latents_scale, latents_bias
                    ).to(device)
                gt_found = True
                break
        if gt_found:
            break
    gt_xs = gt_xs.view(sample_batch_size, 6 * 4, 64, 64)  # B x 24 x 64 x 64
    # If we couldn't find an exact match, just take the first batch
    if not gt_found:
        gt_raw_images, gt_xs, _ = next(iter(train_dataloader))

    assert gt_raw_images.shape[-1] == args.resolution

    # Create fixed noise for this process
    fixed_noise = torch.randn(
        (1, args.in_channels, latent_size, latent_size), device=device
    )

    # Set up conditioning for fixed noise samples
    fixed_class_ids = torch.tensor([selected_perturbation], device=device)
    fixed_cell_type_ids = torch.tensor([fixed_cell_type], device=device)

    for epoch in range(args.epochs):
        model.train()
        for raw_image, y, ct in train_dataloader:
            # discard (y, ct) = (1137, 1) by masking the data
            mask = ~((y == 1137) & (ct == 1))
            # Apply the mask to filter the data
            raw_image = raw_image[mask]
            y = y[mask]
            ct = ct[mask]
            if len(raw_image) == 0:
                continue

            B, C, H, W = raw_image.shape
            raw_image = raw_image.to(device)
            x = raw_image.view(B * C, 1, H, W)
            x = x.repeat(1, 3, 1, 1)  # B*6 x 3 x 512 x 512

            y = y.to(device)
            ct = ct.to(device)
            z = None
            if args.legacy:
                # In our early experiments, we accidentally apply label dropping twice:
                # once in train.py and once in sit.py.
                # We keep this option for exact reproducibility with previous runs.
                drop_ids = torch.rand(y.shape[0], device=y.device) < args.cfg_prob
                labels = torch.where(drop_ids, args.num_classes, y)
            else:
                labels = y
            with torch.no_grad():
                # move x -> [-1, 1]
                x = x * 2 - 1
                x = vae.encode(x).latent_dist  # B*6 x 4 x 64 x 64
                x = sample_posterior_2(
                    x.mean,
                    x.std,
                    latents_scale=latents_scale,
                    latents_bias=latents_bias,
                )
                x = x.view(B, 6 * 4, 64, 64)  # B x 24 x 64 x 64

                zs = []
                with accelerator.autocast():
                    for encoder, encoder_type, arch in zip(
                        encoders, encoder_types, architectures
                    ):
                        raw_image_ = preprocess_raw_image(raw_image, encoder_type)
                        if "mocov3" in encoder_type:
                            z = encoder.forward_features(raw_image_)
                            z = z = z[:, 1:]
                        if "dinov2" in encoder_type:
                            z = encoder.forward_features(raw_image_)
                            z = z["x_norm_patchtokens"]
                        if "openphenom" in encoder_type:
                            z = encoder.forward_features(raw_image_)
                        zs.append(z)

            with accelerator.accumulate(model):
                model_kwargs = dict(y=labels, ct=ct)
                loss, proj_loss = loss_fn(model, x, model_kwargs, zs=zs)
                loss_mean = loss.mean()
                proj_loss_mean = proj_loss.mean()
                loss = loss_mean + proj_loss_mean * args.proj_coeff

                ## optimization
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = model.parameters()
                    grad_norm = accelerator.clip_grad_norm_(
                        params_to_clip, args.max_grad_norm
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if accelerator.sync_gradients:
                    update_ema(ema, model, accelerator)

            ### enter
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
            if global_step % args.checkpointing_steps == 0 and global_step > 0:
                if accelerator.is_main_process:
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": optimizer.state_dict(),
                        "args": args,
                        "steps": global_step,
                    }
                    checkpoint_path = f"{checkpoint_dir}/{global_step:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")

            if global_step == 1 or (
                global_step % args.sampling_steps == 0 and global_step > 0
            ):
                model.eval()

                # List of all cell types to generate samples for
                all_cell_types = [0, 1, 2, 3]

                # Generate samples with changing noise for each cell type and with the fixed noise
                with torch.no_grad():
                    # Generate samples using the fixed noise created earlier
                    samples_fixed = generate_and_process_samples(
                        model,
                        fixed_noise,
                        fixed_class_ids,
                        fixed_cell_type_ids,
                        vae,
                        latent_size,
                        args.resolution,
                        latents_bias,
                        latents_scale,
                        args.path_type,
                        C=6,
                        device=device,
                        heun=False,
                    )
                    # Create changing noise for this process (one per cell type)
                    changing_noise = torch.randn(
                        (1, args.in_channels, latent_size, latent_size), device=device
                    )

                    # Generate samples for each cell type using changing noise
                    samples_changing = generate_and_process_samples_multi_celltype(
                        model,
                        changing_noise,
                        fixed_class_ids,
                        all_cell_types,
                        vae,
                        latent_size,
                        args.resolution,
                        latents_bias,
                        latents_scale,
                        args.path_type,
                        C=6,
                        device=device,
                        heun=False,
                    )
                    # Process real samples for this perturbation for metrics calculation
                    perturbation_samples, perturbation_metadata = (
                        process_perturbation_samples(
                            datamodule,
                            selected_perturbation,
                            num_samples=100,
                            device=device,
                            accelerator=accelerator,
                        )
                    )
                    # Generate perturbation-matched samples
                    if perturbation_samples is not None:
                        generated_samples, generation_metadata = (
                            generate_perturbation_matched_samples(
                                model,
                                selected_perturbation,
                                perturbation_metadata,
                                vae,
                                latent_size,
                                args.resolution,
                                latents_bias,
                                latents_scale,
                                args.path_type,
                                device,
                            )
                        )
                        # Calculate metrics
                        if generated_samples is not None:
                            # Each process calculates metrics on its own samples
                            local_fid, local_kid, local_kid_sd = (
                                calculate_metrics_from_scratch(
                                    perturbation_samples,
                                    generated_samples,
                                    feature_extractor="inception_v3",
                                )
                            )
                            local_fod, local_kod, local_kod_sd = (
                                calculate_metrics_from_scratch(
                                    perturbation_samples,
                                    generated_samples,
                                    feature_extractor="openphenom",
                                )
                            )

                            # Prepare metrics for gathering
                            # Add batch dimension to ensure proper gathering
                            metrics_tensor = torch.tensor(
                                [[local_fid, local_kid, local_fod, local_kod]],
                                device=accelerator.device,
                            )

                            # Get the perturbation ID for each process
                            perturbation_id_tensor = torch.tensor(
                                [selected_perturbation], device=accelerator.device
                            )

                            # Gather metrics and perturbation IDs from all processes
                            gathered_metrics = accelerator.gather(metrics_tensor)
                            gathered_perturbations = accelerator.gather(
                                perturbation_id_tensor
                            )

                            # Only the main process logs the gathered metrics and handles FID-based checkpointing
                            if accelerator.is_main_process:
                                # Calculate average FID across all processes
                                all_fids = [
                                    gathered_metrics[i][0].item()
                                    for i in range(len(gathered_metrics))
                                ]
                                average_fid = (
                                    sum(all_fids) / len(all_fids)
                                    if len(all_fids) > 0
                                    else float("inf")
                                )
                                accelerator.log(
                                    {
                                        f"metrics/average_fid_across_processes": average_fid
                                    },
                                    step=global_step,
                                )

                                # FID-based checkpointing using average FID
                                if average_fid < min_recorded_avg_fid:
                                    min_recorded_avg_fid = average_fid
                                    logger.info(
                                        f"New minimum average FID: {min_recorded_avg_fid:.8f} at step {global_step}. Saving checkpoint."
                                    )

                                    checkpoint_name = (
                                        f"min_AVG_FID_{min_recorded_avg_fid:.8f}.pt"
                                    )
                                    new_best_fid_checkpoint_path = os.path.join(
                                        checkpoint_dir, checkpoint_name
                                    )

                                    checkpoint = {
                                        "model": accelerator.unwrap_model(
                                            model
                                        ).state_dict(),
                                        "ema": ema.state_dict(),
                                        "opt": optimizer.state_dict(),
                                        "args": args,
                                        "steps": global_step,
                                        "avg_fid": min_recorded_avg_fid,
                                    }
                                    torch.save(checkpoint, new_best_fid_checkpoint_path)
                                    logger.info(
                                        f"Saved FID-based checkpoint to {new_best_fid_checkpoint_path}"
                                    )

                                # Log each process's metrics with its perturbation ID
                                for i in range(len(gathered_metrics)):
                                    process_metrics = gathered_metrics[i]
                                    process_perturbation = int(
                                        gathered_perturbations[i].item()
                                    )

                                    accelerator.log(
                                        {
                                            f"metrics/perturbation_{process_perturbation}/fid": float(
                                                process_metrics[0].item()
                                            ),
                                            f"metrics/perturbation_{process_perturbation}/kid": float(
                                                process_metrics[1].item()
                                            ),
                                            f"metrics/perturbation_{process_perturbation}/fod": float(
                                                process_metrics[2].item()
                                            ),
                                            f"metrics/perturbation_{process_perturbation}/kod": float(
                                                process_metrics[3].item()
                                            ),
                                        },
                                        step=global_step,
                                    )

                # Gather samples across processes
                samples_fixed_gathered = accelerator.gather(
                    samples_fixed.to(torch.float32)
                )

                # Process the samples with changing noise and multiple cell types
                samples_changing_gathered = accelerator.gather(
                    samples_changing.to(torch.float32)
                ).squeeze()

                # Convert grayscale to RGB
                rgb_samples_fixed = torch.stack(
                    [
                        to_rgb(img.cpu()[None]).squeeze(0)
                        for img in samples_fixed_gathered
                    ]
                )

                rgb_samples_changing = torch.stack(
                    [
                        to_rgb(img.cpu()[None]).squeeze(0)
                        for img in samples_changing_gathered
                    ]
                )

                # Reshape samples_changing from [process*cell_types, 1, H, W] to [cell_types, processes, 3, H, W]
                num_cell_types = len(all_cell_types)
                num_processes = accelerator.num_processes
                rgb_samples_changing = rgb_samples_changing.reshape(
                    num_processes, num_cell_types, *rgb_samples_changing.shape[1:]
                )

                # Transpose to get [cell_types, processes, 3, H, W]
                rgb_samples_changing = rgb_samples_changing.transpose(1, 0)

                # Reshape to [cell_types*processes, 3, H, W] for visualization
                rgb_samples_changing = rgb_samples_changing.reshape(
                    -1, *rgb_samples_changing.shape[2:]
                )

                # Create captions
                fixed_noise_caption = f"Fixed noise samples - Process {process_index}, Pert {selected_perturbation}"
                multi_cell_caption = (
                    f"Multiple cell types for Pert {selected_perturbation}"
                )
                # Decode ground truth samples for visualization
                with torch.no_grad():
                    gt_samples = process_latents_through_vae(
                        gt_xs,
                        vae,
                        latent_size,
                        args.resolution,
                        latents_bias,
                        latents_scale,
                        C=6,
                    )
                    # gt_samples = vae.decode(
                    #     (gt_xs - latents_bias) / latents_scale
                    # ).sample
                    # gt_samples = (gt_samples + 1) / 2.0
                # Log the samples
                gt_samples = accelerator.gather(gt_samples.to(torch.float32))
                if accelerator.is_main_process:
                    rgb_gt_samples = torch.stack(
                        [to_rgb(img.cpu()[None]).squeeze(0) for img in gt_samples]
                    )
                    accelerator.log(
                        {
                            "gt_samples": wandb.Image(rgb_gt_samples),
                            "samples_fixed_noise": wandb.Image(
                                rgb_samples_fixed, caption=fixed_noise_caption
                            ),
                            "samples_changing_noise_multi_cell": wandb.Image(
                                rgb_samples_changing, caption=multi_cell_caption
                            ),
                        },
                        step=global_step,
                    )

                logging.info("Generating all sample types done.")
                model.train()

            logs = {
                "loss": accelerator.gather(loss_mean).mean().detach().item(),
                "proj_loss": accelerator.gather(proj_loss_mean).mean().detach().item(),
                "grad_norm": accelerator.gather(grad_norm).mean().detach().item(),
            }
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Done!")
    accelerator.end_training()


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument("--output-dir", type=str, default="exps")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--logging-dir", type=str, default="logs")
    parser.add_argument("--report-to", type=str, default="wandb")
    parser.add_argument("--sampling-steps", type=int, default=5000)
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--model", type=str)
    parser.add_argument("--num-classes", type=int, default=1139)
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument(
        "--fused-attn", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--qk-norm", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--data-dir", type=str, default="../data/imagenet256")
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--use-vae-embeddings", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--vae-embeddings-dir", type=str, default=None)
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument(
        "--mixed-precision", type=str, default="fp16", choices=["no", "fp16", "bf16"]
    )
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--max-train-steps", type=int, default=400000)
    parser.add_argument("--in-channels", type=int, default=4)
    parser.add_argument("--checkpointing-steps", type=int, default=50000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument(
        "--adam-beta1",
        type=float,
        default=0.9,
        help="The beta1 parameter for the Adam optimizer.",
    )
    parser.add_argument(
        "--adam-beta2",
        type=float,
        default=0.999,
        help="The beta2 parameter for the Adam optimizer.",
    )
    parser.add_argument(
        "--adam-weight-decay", type=float, default=0, help="Weight decay to use."
    )
    parser.add_argument(
        "--adam-epsilon",
        type=float,
        default=1e-08,
        help="Epsilon value for the Adam optimizer",
    )
    parser.add_argument(
        "--max-grad-norm", default=1, type=float, help="Max gradient norm."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--path-type", type=str, default="linear", choices=["linear", "cosine"]
    )
    parser.add_argument("--prediction", type=str, default="v", choices=["v"])
    parser.add_argument("--cfg-prob", type=float, default=0.1)
    parser.add_argument("--enc-type", type=str, default="dinov2-vit-b")
    parser.add_argument("--proj-coeff", type=float, default=0.5)
    parser.add_argument(
        "--weighting",
        default="uniform",
        type=str,
        help="Weighting scheme for loss calculation.",
    )
    parser.add_argument(
        "--legacy", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--all-perturbations", action="store_true", help="Evaluate on all perturbations"
    )
    parser.add_argument(
        "--perturbations",
        type=str,
        nargs="+",
        default=[],
        help="List of perturbation IDs to evaluate",
    )
    parser.add_argument(
        "--random-pert-subset",
        action="store_true",
        help="Choose 50 random perturbations from the full set",
    )

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
