import inspect
from typing import Tuple

import pytorch_lightning as pl
import timm.models.vision_transformer as vit
import torch
import torch.nn as nn
import torch.optim as optim
from lion_pytorch import Lion

from losses.supervised_contrastive_loss import SupervisedContrastiveLoss
from data.data_utils import plot_queue_umap
from modules.densenet import DenseNetBackbone
from modules.openphenom import OpenPhenomEncoder
from modules.vit import vit_base_patch32_512
from omegaconf import DictConfig
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision import models
from torchvision.models import ResNet50_Weights
from torchvision.transforms.v2 import CutMix
from transformers import ViTMAEForPreTraining, ViTModel, ViTConfig
from pl_modules.pl_module import PerturbationContrastiveModule
from modules.weightinflatedunet import WeightInflatedUNet2DConditionModel
from diffusers import DDPMScheduler

from transformers import AutoModel
import math
from data.data_utils import to_rgb
import numpy as np


class DisentangledDiffusionModule(pl.LightningModule):
    def __init__(self, args: DictConfig):
        """
        Args:
            args: configuration containing:
                - encoder_type (str): type of encoder to use ("vit", "openphenom", etc.)
                - img_size (tuple): image dimensions, e.g. (6, 512, 512)
                - projection_hidden_dim (int): hidden dimension of the projection MLP
                - projection_dim (int): output embedding dimension
                - temperature (float): temperature parameter for the contrastive loss
                - freeze_encoder (bool): whether to freeze the encoder during training
                - optimizer_type, max_lr, min_lr, weight_decay, betas, eps, warmup_epochs, num_epochs (others)
        """
        super(DisentangledDiffusionModule, self).__init__()

        self.mae = AutoModel.from_pretrained(
            "recursionpharma/OpenPhenom", trust_remote_code=True
        )
        self.mae.eval()

        self.shared_unet = WeightInflatedUNet2DConditionModel(
            args.model_id, args.feature_dim, args.feature_dim
        )

        self.crops = args.crops  # 4
        self.patch_dim = args.patch_dim  # 16
        self.img_dim = args.img_size[1]  # 512
        self.cropped_img_dim = args.img_size[1] // (self.crops // 2)  # 512 / 2 = 256
        self.patches = (self.cropped_img_dim // self.patch_dim) * (
            self.cropped_img_dim // self.patch_dim
        )  # (256 / 16) * (256 / 16) = 256
        self.channels = args.channels  # 6
        self.num_classes = args.num_classes
        self.num_timesteps = args.num_timesteps
        self.feature_dim = args.feature_dim
        self.disentangler_feat_dim = args.disentangler_feat_dim  # 512
        self.channel_emb_dim = (
            self.shared_unet.unet.config.cross_attention_dim
            - self.disentangler_feat_dim
        )  # 768 - 512 = 256
        self.prediction_type = args.prediction_type
        self.loss_type = args.loss_type
        self.classifier_free = args.classifier_free

        # conditioning embeddings
        self.use_fixed_embeds = args.use_fixed_embeds
        self.use_precomputed_embeds = args.use_precomputed_embeds
        if not self.use_precomputed_embeds:
            assert self.use_fixed_embeds, (
                "If not using precomputed embeddings, must use fixed embeddings "
                "(i.e., a frozen disentangler)."
            )

        self.channel_embeddings = nn.Embedding(
            self.channels, self.channel_emb_dim, _freeze=self.use_fixed_embeds
        )
        if self.use_precomputed_embeds:
            self.precomputed_embeds_path = args.precomputed_embeds_path
            self.pert_embeds = torch.from_numpy(np.load(self.precomputed_embeds_path))
            # create nn.embeddings from pert_embeds
            self.pert_embeddings = nn.Embedding.from_pretrained(
                self.pert_embeds, freeze=self.use_fixed_embeds
            )
        else:
            self.disentangler = PerturbationContrastiveModule.load_from_checkpoint(
                args.disentangler_checkpoint
            )
            self.disentangler.eval()

        self.instance_norm = nn.InstanceNorm2d(args.channels, affine=False, eps=1e-6)

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_timesteps, beta_schedule="squaredcos_cap_v2"
        )

        self.criterion = nn.MSELoss()
        self.clip_grad_norm = args.clip_grad_norm

        # self.proj = nn.Linear(512, 768)

        self.freeze_weights()
        self.save_hyperparameters()

    def freeze_weights(self):
        """Freeze mae and disentangler weights."""
        # freeze disentangler
        if not self.use_precomputed_embeds:
            for param in self.disentangler.parameters():
                param.requires_grad = False
        # freeze mae
        for param in self.mae.parameters():
            param.requires_grad = False

    def cropify(self, im: torch.Tensor) -> torch.Tensor:
        """
        Crops an image tensor of shape (B, 6, 512, 512) into 4 non-overlapping patches,
        each of shape (B*4, 6, 256, 256).

        Parameters
        ----------
        im : torch.Tensor
            Input image tensor of shape (B, 6, 512, 512).

        Returns
        -------
        torch.Tensor
            Cropped patches of shape (B*4, 6, 256, 256).
        """
        B = im.shape[0]
        # Reshape into 6 chunks along height and width.
        img = im.view(
            B,
            self.channels,
            self.crops // 2,
            self.cropped_img_dim,
            self.crops // 2,
            self.cropped_img_dim,
        )
        # Permute to bring the crop dimensions forward: (B, 2, 2, 6, 256, 256)
        img = img.permute(0, 2, 4, 1, 3, 5)
        # Flatten the crop dimensions into the batch dimension.
        return img.reshape(
            B * (self.crops // 2) * (self.crops // 2),
            self.channels,
            self.cropped_img_dim,
            self.cropped_img_dim,
        )

    def unflatten_tokens(
        self,
        tokens: torch.Tensor,
        patch_size: int,
        num_modalities: int = 1,
        channel_agnostic: bool = False,
    ) -> torch.Tensor:
        """
        Unflattens tokens (N, L, patch_size**2 * C) into image tensor (N, C, H, W)
        where H = W = sqrt(L / num_modalities) * patch_size.

        Parameters
        ----------
        tokens : torch.Tensor
            Input token tensor of shape (N, L, patch_size**2 * C).
        patch_size : int
            The side length of each patch.
        num_modalities : int, optional
            Number of modalities (used as the number of channels in this case).
        channel_agnostic : bool, optional
            If True, interprets the tokens channel-agnostically (default: False).

        Returns
        -------
        img : torch.Tensor
            Reconstructed image tensor of shape (N, C, H, W).
        """
        # Compute the spatial grid size of tokens per modality.
        grid_tokens = tokens.shape[1] // num_modalities
        h = w = int(math.sqrt(grid_tokens))
        if h * w != grid_tokens:
            raise ValueError(
                "The square root of the number of tokens per modality is not an integer."
            )

        if channel_agnostic:
            # Reshape to (N, num_modalities, h, w, patch_size, patch_size)
            # Here "-1" infers the num_modalities since: tokens.shape[1] == num_modalities * h * w.
            x = tokens.reshape(tokens.shape[0], -1, h, w, patch_size, patch_size)
            # Permute to (N, num_modalities, h, patch_size, w, patch_size)
            x = x.permute(0, 1, 2, 4, 3, 5)
        else:
            # For non-channel-agnostic case.
            x = tokens.reshape(tokens.shape[0], h, w, patch_size, patch_size, -1)
            x = x.permute(0, 5, 1, 3, 2, 4)
        # Merge the spatial patches back together.
        img = x.reshape(x.shape[0], -1, h * patch_size, w * patch_size)
        return img

    def uncropify(self, crops: torch.Tensor) -> torch.Tensor:
        """
        Reassembles cropped patches (B*4, 6, 256, 256) into the original image tensor (B, 6, 512, 512).

        Parameters
        ----------
        crops : torch.Tensor
            Cropped patches of shape (B*4, 6, 256, 256).

        Returns
        -------
        torch.Tensor
            Reconstructed image tensor of shape (B, 6, 512, 512).
        """
        B = crops.shape[0] // self.crops
        # Reshape to restore the spatial grid: (B, 2, 2, 6, 256, 256)
        img = crops.view(
            B,
            self.crops // 2,
            self.crops // 2,
            self.channels,
            self.cropped_img_dim,
            self.cropped_img_dim,
        )
        # Inverse the permutation applied in cropify.
        img = img.permute(0, 3, 1, 4, 2, 5)
        # Reshape to merge the patches back into full image dimensions.
        return img.reshape(B, self.channels, self.img_dim, self.img_dim)

    def iterative_denoise_latent(
        self,
        current_latent: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        t_start: int,
    ) -> torch.Tensor:
        """
        Iteratively denoises the latent from timestep t_start down to 0,
        conditioning on encoder_hidden_states and channel embeddings.

        Args:
            current_latent (torch.Tensor):
                Shape (B, CROPS, channels, PATCHES, D). The current noisy latent.
            encoder_hidden_states (torch.Tensor):
                Shape (B*crops, T, feature_dim). The disentangler embeddings for each timestep.
            t_start (int):
                The initial timestep index from which we start going down to 0.

        Returns:
            torch.Tensor:
                The denoised latent of the same shape as `current_latent`.
        """
        B, CROPS, num_channels, PATCHES, D = current_latent.shape
        patch_grid = int(math.sqrt(PATCHES))
        device = current_latent.device

        for t in reversed(range(t_start + 1)):
            t_tensor = torch.full(
                (B * CROPS,), t, device=device, dtype=torch.long, requires_grad=False
            )

            for ch in range(num_channels):
                # Reshape channel latent to U-Net’s expected shape
                latent_ch = current_latent[:, :, ch, :, :].view(B * CROPS, PATCHES, D)
                latent_ch = latent_ch.view(
                    B * CROPS, patch_grid, patch_grid, D
                ).permute(0, 3, 1, 2)
                assert latent_ch.shape == (
                    B * CROPS,
                    D,
                    patch_grid,
                    patch_grid,
                ), f"Expected shape {(B*CROPS, D, patch_grid, patch_grid)}, got {latent_ch.shape}"
                with torch.no_grad():
                    # Build channel-conditioned states for the U-Net
                    channel_emb = self.channel_embeddings.weight[ch]
                    channel_emb = channel_emb.unsqueeze(0).unsqueeze(0)
                    channel_emb = channel_emb.repeat(B * CROPS, self.num_timesteps, 1)

                    class_and_ch_conditioning = torch.cat(
                        [encoder_hidden_states, channel_emb],
                        dim=-1,  # shape: (B*crops, T, D + channel_emb_dim)
                    )

                    # Predict the noise
                    model_out = self.shared_unet(
                        latent_ch,
                        t_tensor,
                        class_and_ch_conditioning,
                        return_dict=False,
                    )[0]
                # If v-pred, convert to eps
                if self.prediction_type == "v_pred":
                    alpha_t = self.noise_scheduler.alphas_cumprod[t_tensor] ** 0.5
                    # alpha_t shape = (B*CROPS,)

                    # Expand for broadcasting => (B*CROPS, 1, 1)
                    alpha_t = alpha_t.view(-1, 1, 1, 1)

                    # model_out => shape (B*CROPS, D, patch_grid, patch_grid)
                    # latent_ch => shape (B*CROPS, D, patch_grid, patch_grid)
                    noise_pred = (
                        alpha_t * model_out + torch.sqrt(1 - alpha_t**2) * latent_ch
                    )
                else:
                    # eps-pred
                    noise_pred = model_out

                # Use the scheduler step to get the new latent
                new_latent_ch = self.noise_scheduler.step(
                    noise_pred, t, latent_ch
                ).prev_sample

                # Reshape back to (B, CROPS, PATCHES, D)
                new_latent_ch = new_latent_ch.permute(0, 2, 3, 1).reshape(
                    B, CROPS, PATCHES, D
                )
                current_latent[:, :, ch, :, :] = new_latent_ch

        return current_latent

    def add_initial_noise(self, latent: torch.Tensor, t_init: int) -> torch.Tensor:
        """
        Adds noise to each channel at timestep t_init.

        Args:
            latent (torch.Tensor): (B, CROPS, channels, PATCHES, D)
            t_init (int): The noise level (usually num_timesteps - 1)

        Returns:
            torch.Tensor: Noisy latent of the same shape.
        """
        B, CROPS, num_channels, PATCHES, D = latent.shape
        patch_grid = int(math.sqrt(PATCHES))
        device = latent.device

        noisy_latent = latent.clone()
        for ch in range(num_channels):
            latent_ch = noisy_latent[:, :, ch, :, :].view(B * CROPS, PATCHES, D)
            latent_ch = latent_ch.view(B * CROPS, patch_grid, patch_grid, D).permute(
                0, 3, 1, 2
            )
            assert latent_ch.shape == (
                B * CROPS,
                D,
                patch_grid,
                patch_grid,
            ), f"Expected shape {(B*CROPS, D, patch_grid, patch_grid)}, got {latent_ch.shape}"

            noise = torch.randn_like(latent_ch)
            timesteps = torch.full(
                (B * CROPS,), t_init, device=device, dtype=torch.long
            )
            noisy_latent_ch = self.noise_scheduler.add_noise(
                latent_ch, noise, timesteps
            )

            noisy_latent_ch = noisy_latent_ch.permute(0, 2, 3, 1).reshape(
                B, CROPS, PATCHES, D
            )
            noisy_latent[:, :, ch, :, :] = noisy_latent_ch

        return noisy_latent

    def sample_and_plot(
        self, x: torch.Tensor, y: torch.Tensor, split: str
    ) -> torch.Tensor:
        """
        Takes an input batch x, encodes it to a latent space, adds noise at the
        highest timestep, and then denoises iteratively using the channel-wise U-Nets.
        It decodes the latent to image space and plots the reconstruction.
        """
        # Only run on main process
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return

        B = x.shape[0]

        # 1) Normalize + cropify
        normed_x = self.instance_norm(x)
        cropped_x = self.cropify(normed_x)

        # 2) Encode with MAE
        latent, _, ind_restore = self.mae.encoder.forward_masked(cropped_x, 0.0)
        latent = latent.view(
            B, self.crops, self.channels * self.patches + 1, self.feature_dim
        )
        latent = latent[:, :, 1:, :].view(
            B, self.crops, self.channels, self.patches, self.feature_dim
        )
        N, CROPS, _, PATCHES, D = latent.shape
        patch_grid = int(math.sqrt(PATCHES))

        # 3) Add initial noise at t_init
        t_init = self.num_timesteps - 1
        current_latent = self.add_initial_noise(latent, t_init)

        # 4) Build encoder hidden states
        if self.use_precomputed_embeds:
            encoder_hidden_states = self.pert_embeddings(y)
        else:
            encoder_hidden_states = self.disentangler(normed_x)
        encoder_hidden_states = encoder_hidden_states.unsqueeze(1).repeat(
            1, self.crops, 1
        )  # (B, crops, D)
        encoder_hidden_states = encoder_hidden_states.unsqueeze(2).repeat(
            1, 1, self.num_timesteps, 1
        )  # (B, crops, T, D)
        encoder_hidden_states = encoder_hidden_states.view(
            B * self.crops, self.num_timesteps, -1
        )

        # 5) Denoise iteratively
        current_latent = self.iterative_denoise_latent(
            current_latent, encoder_hidden_states, t_init
        )

        current_latent = current_latent.reshape(
            N, CROPS, self.channels * self.patches, D
        )
        # 6) Log MSE in latent space
        latent_mse = self.criterion(
            current_latent, latent.view(N, CROPS, self.channels * self.patches, D)
        )
        self.log(
            f"{split}/latent_mse_after_denoising",
            latent_mse,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        # 7) Re-insert CLS token + decode
        current_latent = torch.cat(
            [torch.zeros(N, CROPS, 1, D, device=x.device), current_latent], dim=2
        ).reshape(N * CROPS, self.channels * self.patches + 1, D)

        reconstruction = self.mae.decode_to_reconstruction(
            current_latent,
            ind_restore,
            self.mae.encoder_decoder_proj,
            self.mae.decoder,
            self.mae.decoder_pred,
        )

        x_hat = self.unflatten_tokens(
            reconstruction.cpu(),
            patch_size=self.patch_dim,
            num_modalities=self.channels,
            channel_agnostic=True,
        )
        x_hat = self.uncropify(x_hat).to(x.device)

        # 8) Un-standardize & plot
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True) + 1e-6
        recons_x = x_hat * std + mean

        x_rgb = torch.cat([to_rgb(img.unsqueeze(0)) for img in x.cpu()], dim=0)
        x_hat_rgb = torch.cat(
            [to_rgb(img.unsqueeze(0)) for img in recons_x.cpu()], dim=0
        )
        self.logger.log_image(
            f"{split}/recons_orig",
            images=[
                x_hat_rgb[0].permute(1, 2, 0).cpu().detach().numpy(),
                x_rgb[0].permute(1, 2, 0).cpu().detach().numpy(),
            ],
        )
        if split == "val":
            # log ch-wise images
            for ch in range(self.channels):
                self.logger.log_image(
                    f"{split}/recons_orig_ch_{ch}",
                    images=[
                        recons_x[0, ch].cpu().detach().numpy(),
                        x[0, ch].cpu().detach().numpy(),
                    ],
                )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        normed_x = self.instance_norm(x)
        cropped_x = self.cropify(normed_x)
        latent, _, ind_restore = self.mae.encoder.forward_masked(cropped_x, 0.0)
        latent = latent.view(
            B, self.crops, self.channels * self.patches + 1, self.feature_dim
        )  # Reshape CLS token at the right level
        latent = latent[:, :, 1:, :].view(
            B, self.crops, self.channels, self.patches, self.feature_dim
        )  # Drop CLS token & reshape correctly -> (B, CROPS, C, PATCHES, D)
        N, CROPS, _, PATCHES, D = latent.shape

        # Prepare outputs
        preds_unet = torch.zeros_like(latent)  # (N, CROPS, channels, PATCHES, D)
        noise_content = torch.zeros_like(latent)  # same shape
        timesteps_all = torch.zeros(
            (N, CROPS, self.channels), device=x.device, dtype=torch.long
        )  # store the timesteps (N, CROPS, channels)

        # Build encoder hidden states
        if self.use_precomputed_embeds:
            encoder_hidden_states = self.pert_embeddings(y)
        else:
            encoder_hidden_states = self.disentangler(normed_x)
        # Expand for crops and timesteps
        encoder_hidden_states = encoder_hidden_states.unsqueeze(1).repeat(
            1, self.crops, 1
        )  # shape is (B, crops, D)
        encoder_hidden_states = encoder_hidden_states.unsqueeze(2).repeat(
            1, 1, self.num_timesteps, 1
        )  # (B, crops, T, D)
        encoder_hidden_states = encoder_hidden_states.view(
            B * self.crops, self.num_timesteps, -1
        )  # (B*crops, T, D)

        # Loop over channels
        for ch in range(self.channels):
            latent_ch = latent[:, :, ch, :, :].view(N * CROPS, PATCHES, D)
            latent_ch = latent_ch.view(
                N * CROPS, int(math.sqrt(PATCHES)), int(math.sqrt(PATCHES)), D
            )
            latent_ch = torch.permute(latent_ch, (0, 3, 1, 2))

            # Sample random timesteps for this channel
            timesteps = torch.randint(
                0, self.num_timesteps, (N * CROPS,), device=x.device
            ).long()
            timesteps_ch_2d = timesteps.view(N, CROPS)

            # Sample random noise
            noise = torch.randn_like(latent_ch)  # sample noise to add to the latent
            # add noise
            noisy_latent_ch = self.noise_scheduler.add_noise(
                latent_ch, noise, timesteps
            )

            # Prepare conditioning
            channel_emb = self.channel_embeddings.weight[ch]
            # expand it so it matches (B*crops, T, channel_emb_dim):
            channel_emb = channel_emb.unsqueeze(0).unsqueeze(
                0
            )  # (1, 1, channel_emb_dim)
            channel_emb = channel_emb.repeat(B * CROPS, self.num_timesteps, 1)
            class_and_ch_conditioning = torch.cat(
                [encoder_hidden_states, channel_emb],
                dim=-1,  # produce shape (B*crops, T, D + channel_emb_dim)
            )

            # U-net forward
            pred_ch = self.shared_unet(
                noisy_latent_ch, timesteps, class_and_ch_conditioning, return_dict=False
            )[0]

            # reshape predictions and noise back to (N, CROPS, PATCHES, D)
            pred_ch = pred_ch.permute(0, 2, 3, 1).reshape(N, CROPS, PATCHES, D)
            noise = noise.permute(0, 2, 3, 1).reshape(N, CROPS, PATCHES, D)

            preds_unet[:, :, ch, :, :] = pred_ch
            noise_content[:, :, ch, :, :] = noise
            timesteps_all[:, :, ch] = timesteps_ch_2d

        return preds_unet, noise_content, latent, timesteps_all

    def calculate_velocity(
        self,
        timesteps_all: torch.Tensor,  # shape (N, CROPS, channels)
        noise: torch.Tensor,  # shape (N, CROPS, channels, PATCHES, D)
        x_0_latent: torch.Tensor,  # shape (N, CROPS, channels, PATCHES, D) -- clean (unnoised) latent
    ) -> torch.Tensor:
        """
        Calculate the velocity prediction from the noise (eps) and the clean latent x_0_latent
        at each timestep, using the standard formula:

            v = alpha_t * eps - sqrt(1 - alpha_t^2) * x_0

        Args:
            timesteps_all (torch.Tensor): (N, CROPS, channels) random timesteps used for each sample-channel.
            noise (torch.Tensor): (N, CROPS, channels, PATCHES, D) the sampled noise eps.
            x_0_latent (torch.Tensor): (N, CROPS, channels, PATCHES, D) the clean (unnoised) latent.

        Returns:
            torch.Tensor:
                The velocity prediction of shape (N, CROPS, channels, PATCHES, D).
        """
        N, CROPS, CH = timesteps_all.shape
        t_flat = timesteps_all.view(-1)  # shape (N*CROPS*channels,)

        # Get alpha_t for each element
        alpha_t_flat = self.noise_scheduler.alphas_cumprod[t_flat] ** 0.5
        # shape => (N*CROPS*channels,)

        # Reshape alpha_t back to (N, CROPS, channels)
        alpha_t = alpha_t_flat.view(N, CROPS, CH)

        # Expand alpha_t to match (N, CROPS, channels, PATCHES, D)
        alpha_t = alpha_t.unsqueeze(-1).unsqueeze(-1)  # => (N, CROPS, channels, 1, 1)

        # velocity = alpha_t * eps - sqrt(1 - alpha_t^2) * x_0_latent
        velocity = alpha_t * noise - torch.sqrt(1 - alpha_t**2) * x_0_latent
        return velocity

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        preds, noise, latents_0, timesteps_all = self.forward(x, y)
        if self.prediction_type == "eps":
            target = noise
        elif self.prediction_type == "v_pred":
            target = self.calculate_velocity(timesteps_all, noise, latents_0)
        loss = self.criterion(preds, target)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        if batch_idx % 1000 == 999:
            self.sample_and_plot(x, y, split="train")
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        preds, noise, latents_0, timesteps_all = self.forward(x, y)
        if self.prediction_type == "eps":
            target = noise
        elif self.prediction_type == "v_pred":
            target = self.calculate_velocity(timesteps_all, noise, latents_0)
        loss = self.criterion(preds, target)
        self.log(
            "val_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        if batch_idx % 2000 == 0:
            self.sample_and_plot(x, y, split="val")

        return loss

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        preds, noise, latents_0, timesteps_all = self.forward(x, y)
        if self.prediction_type == "eps":
            target = noise
        elif self.prediction_type == "v_pred":
            target = self.calculate_velocity(timesteps_all, noise, latents_0)
        loss = self.criterion(preds, target)
        self.log(
            "test_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        if batch_idx % 1000 == 0:
            self.sample_and_plot(x, y, split="test")

        return loss

    def configure_optimizers(self) -> dict:
        """Configure the optimizer and learning rate scheduler similarly to your classifier."""
        args = self.hparams.args
        params = list(self.shared_unet.parameters())
        # Only add embeddings to the optimizer if they're not fixed
        if not self.use_fixed_embeds:
            params += list(self.channel_embeddings.parameters())
            # If using precomputed embeddings, add them
            if self.use_precomputed_embeds:
                params += list(self.pert_embeddings.parameters())

        if args.optimizer_type == "sgd":
            optimizer = optim.SGD(
                params, lr=args.max_lr, momentum=0.9, weight_decay=args.weight_decay
            )
        elif args.optimizer_type == "adamw":
            fused_avail = "fused" in inspect.signature(optim.AdamW).parameters
            optimizer = optim.AdamW(
                params,
                lr=args.max_lr,
                betas=(args.betas[0], args.betas[1]),
                eps=args.eps,
                weight_decay=args.weight_decay,
                fused=fused_avail,
            )
        elif args.optimizer_type == "lion":
            optimizer = Lion(
                params,
                lr=args.max_lr,
                betas=(args.betas[0], args.betas[1]),
                use_triton=True,
                weight_decay=args.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {args.optimizer_type}")

        # Setup schedulers: linear warmup followed by cosine annealing
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            total_iters=args.warmup_epochs,
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=args.num_epochs - args.warmup_epochs,
            eta_min=args.min_lr,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[args.warmup_epochs],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer):
        # for name, param in self.named_parameters():
        #     if param.requires_grad and param.grad is None:
        #         print(f"Parameter {name} is trainable but not used in the computation graph.")
        #     elif param.requires_grad:
        #         print(name)
        # breakpoint()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.parameters(), max_norm=self.clip_grad_norm
        )
        self.log(
            "grad_norm",
            grad_norm,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            sync_dist=True,
        )
