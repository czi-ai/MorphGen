import inspect
import math
import os
from typing import List, Tuple, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
from diffusers import AutoencoderKL
from lion_pytorch import Lion
from omegaconf import DictConfig
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision.transforms import Normalize
from torchvision.utils import save_image

from data.data_utils import to_rgb
from modules.sit import SiT_models
from pl_modules.pl_module import PerturbationContrastiveModule
from utils.utils import get_score_from_velocity, load_encoder


class DisentangledDiffusionModuleREPA(pl.LightningModule):
    def __init__(self, args: DictConfig):
        super(DisentangledDiffusionModuleREPA, self).__init__()
        self.path_type = args.interpolant_path_type
        self.proj_coeff = args.proj_coeff
        self.encoder_name = args.encoder_name
        self.encoder = load_encoder(args.encoder_name, args.img_size[1], args)
        self.encoder.eval()
        # you can try "CompVis/stable-diffusion-v1-4", subfolder="vae" too
        self.vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-mse")
        self.vae.eval()

        block_kwargs = {"fused_attn": args.fused_attn, "qk_norm": args.qk_norm}
        latent_size = args.img_size[1] // 8
        self.diff_model = SiT_models[args.model_name](
            input_size=latent_size,
            num_classes=args.num_classes,
            use_cfg=(args.cfg_prob > 0),
            z_dims=[args.feature_dim],
            encoder_depth=args.sit_encoder_depth,
            **block_kwargs,
        )
        self.latents_scale = torch.tensor([0.18215, 0.18215, 0.18215, 0.18215]).view(
            1, 4, 1, 1
        )
        self.latents_bias = torch.tensor([0.0, 0.0, 0.0, 0.0]).view(1, 4, 1, 1)

        self.img_dim = args.img_size[1]  # 512
        self.channels = args.channels  # 6
        self.num_classes = args.num_classes  # 1139

        self.feature_dim = args.feature_dim
        self.disentangler_feat_dim = args.disentangler_feat_dim  # 512
        self.channel_emb_dim = 640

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
            self.pert_embeddings.eval()
            self.channel_embeddings.eval()
            self.diff_model.y_embedder = None
        else:
            self.disentangler = PerturbationContrastiveModule.load_from_checkpoint(
                args.disentangler_checkpoint
            )
            self.disentangler.eval()

        self.criterion = nn.MSELoss()
        self.instance_norm = nn.InstanceNorm2d(args.channels, affine=False, eps=1e-6)
        self.clip_grad_norm = args.clip_grad_norm

        # sampling params
        self.heun = args.heun
        self.cfg_scale = args.cfg_scale
        self.guidance_low = args.guidance_low
        self.guidance_high = args.guidance_high
        self.sample_mode = args.sample_mode
        self.num_timesteps = args.num_timesteps

        self.freeze_weights()
        self.save_hyperparameters()

    def freeze_weights(self):
        """Freeze vae, encoder and disentangler weights."""
        # freeze disentangler
        if not self.use_precomputed_embeds:
            for param in self.disentangler.parameters():
                param.requires_grad = False
        # freeze encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        # freeze vae
        for param in self.vae.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def sample_posterior(self, moments):
        if moments.device != self.latents_scale.device:
            self.latents_scale = self.latents_scale.to(moments.device)
            self.latents_bias = self.latents_bias.to(moments.device)
        mean, std = torch.chunk(moments, 2, dim=1)
        z = mean + std * torch.randn_like(mean)
        z = z * self.latents_scale + self.latents_bias
        return z

    def euler_sampler(self, latents: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # setup conditioning
        if self.cfg_scale > 1.0:
            y_null = torch.zeros(y.size(0), 1152, device=y.device)

        _dtype = latents.dtype
        t_steps = torch.linspace(1, 0, self.num_timesteps + 1, dtype=torch.float64)
        x_next = latents.to(torch.float64)
        device = x_next.device

        with torch.no_grad():
            for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
                x_cur = x_next
                if (
                    self.cfg_scale > 1.0
                    and t_cur <= self.guidance_high
                    and t_cur >= self.guidance_low
                ):
                    model_input = torch.cat([x_cur] * 2, dim=0)
                    y_cur = torch.cat([y, y_null], dim=0)
                else:
                    model_input = x_cur
                    y_cur = y
                kwargs = dict(y=y_cur)
                time_input = (
                    torch.ones(model_input.size(0)).to(
                        device=device, dtype=torch.float64
                    )
                    * t_cur
                )
                d_cur = self.diff_model(
                    model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), **kwargs
                )[0].to(torch.float64)
                if (
                    self.cfg_scale > 1.0
                    and t_cur <= self.guidance_high
                    and t_cur >= self.guidance_low
                ):
                    d_cur_cond, d_cur_uncond = d_cur.chunk(2)
                    d_cur = d_cur_uncond + self.cfg_scale * (d_cur_cond - d_cur_uncond)
                x_next = x_cur + (t_next - t_cur) * d_cur
                if self.heun and (i < self.num_timesteps - 1):
                    if (
                        self.cfg_scale > 1.0
                        and t_cur <= self.guidance_high
                        and t_cur >= self.guidance_low
                    ):
                        model_input = torch.cat([x_next] * 2)
                        y_cur = torch.cat([y, y_null], dim=0)
                    else:
                        model_input = x_next
                        y_cur = y
                    kwargs = dict(y=y_cur)
                    time_input = (
                        torch.ones(model_input.size(0)).to(
                            device=model_input.device, dtype=torch.float64
                        )
                        * t_next
                    )
                    d_prime = self.diff_model(
                        model_input.to(dtype=_dtype),
                        time_input.to(dtype=_dtype),
                        **kwargs,
                    )[0].to(torch.float64)
                    if (
                        self.cfg_scale > 1.0
                        and t_cur <= self.guidance_high
                        and t_cur >= self.guidance_low
                    ):
                        d_prime_cond, d_prime_uncond = d_prime.chunk(2)
                        d_prime = d_prime_uncond + self.cfg_scale * (
                            d_prime_cond - d_prime_uncond
                        )
                    x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

        return x_next

    def euler_maruyama_sampler(
        self, latents: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        # setup conditioning
        if self.cfg_scale > 1.0:
            y_null = torch.zeros(y.size(0), 1152, device=y.device)

        _dtype = latents.dtype

        t_steps = torch.linspace(1.0, 0.04, self.num_timesteps, dtype=torch.float64)
        t_steps = torch.cat([t_steps, torch.tensor([0.0], dtype=torch.float64)])
        x_next = latents.to(torch.float64)
        device = x_next.device

        with torch.no_grad():
            for i, (t_cur, t_next) in enumerate(zip(t_steps[:-2], t_steps[1:-1])):
                dt = t_next - t_cur
                x_cur = x_next
                if (
                    self.cfg_scale > 1.0
                    and t_cur <= self.guidance_high
                    and t_cur >= self.guidance_low
                ):
                    model_input = torch.cat([x_cur] * 2, dim=0)
                    y_cur = torch.cat([y, y_null], dim=0)
                else:
                    model_input = x_cur
                    y_cur = y
                kwargs = dict(y=y_cur)
                time_input = (
                    torch.ones(model_input.size(0)).to(
                        device=device, dtype=torch.float64
                    )
                    * t_cur
                )
                diffusion = 2 * t_cur
                eps_i = torch.randn_like(x_cur).to(device)
                deps = eps_i * torch.sqrt(torch.abs(dt))

                # compute drift
                v_cur = self.diff_model(
                    model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), **kwargs
                )[0].to(torch.float64)
                s_cur = get_score_from_velocity(
                    v_cur, model_input, time_input, path_type=self.path_type
                )
                d_cur = v_cur - 0.5 * diffusion * s_cur
                if (
                    self.cfg_scale > 1.0
                    and t_cur <= self.guidance_high
                    and t_cur >= self.guidance_low
                ):
                    d_cur_cond, d_cur_uncond = d_cur.chunk(2)
                    d_cur = d_cur_uncond + self.cfg_scale * (d_cur_cond - d_cur_uncond)

                x_next = x_cur + d_cur * dt + torch.sqrt(diffusion) * deps

        # last step
        t_cur, t_next = t_steps[-2], t_steps[-1]
        dt = t_next - t_cur
        x_cur = x_next
        if (
            self.cfg_scale > 1.0
            and t_cur <= self.guidance_high
            and t_cur >= self.guidance_low
        ):
            model_input = torch.cat([x_cur] * 2, dim=0)
            y_cur = torch.cat([y, y_null], dim=0)
        else:
            model_input = x_cur
            y_cur = y
        kwargs = dict(y=y_cur)
        time_input = (
            torch.ones(model_input.size(0)).to(device=device, dtype=torch.float64)
            * t_cur
        )

        # compute drift
        v_cur = self.diff_model(
            model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), **kwargs
        )[0].to(torch.float64)
        s_cur = get_score_from_velocity(
            v_cur, model_input, time_input, path_type=self.path_type
        )
        diffusion = 2 * t_cur
        d_cur = v_cur - 0.5 * diffusion * s_cur
        if (
            self.cfg_scale > 1.0
            and t_cur <= self.guidance_high
            and t_cur >= self.guidance_low
        ):
            d_cur_cond, d_cur_uncond = d_cur.chunk(2)
            d_cur = d_cur_uncond + self.cfg_scale * (d_cur_cond - d_cur_uncond)

        mean_x = x_cur + dt * d_cur

        return mean_x

    def sample(self, y: torch.Tensor, split: str) -> torch.Tensor:
        # Only run on main process
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        B = y.size(0)
        device = y.device
        # Build perturbation embeddings
        encoder_hidden_states = self.pert_embeddings(y)
        sampled_imgs = torch.zeros(
            B, self.channels, self.img_dim, self.img_dim, device=device
        )
        # conditioning
        for ch in range(self.channels):
            channel_emb = self.channel_embeddings.weight[ch]
            channel_emb = channel_emb.unsqueeze(0).repeat(B, 1)
            label_embs = torch.cat([encoder_hidden_states, channel_emb], dim=-1)
            z = torch.randn(B, 4, 64, 64, device=y.device)

            # Sample images:
            with torch.no_grad():
                if self.sample_mode == "sde":
                    samples = self.euler_maruyama_sampler(latents=z, y=label_embs).to(
                        torch.float32
                    )
                elif self.sample_mode == "ode":
                    samples = self.euler_sampler(latents=z, y=label_embs).to(
                        torch.float32
                    )
                else:
                    raise NotImplementedError()

                latents_scale = (
                    torch.tensor(
                        [
                            0.18215,
                            0.18215,
                            0.18215,
                            0.18215,
                        ]
                    )
                    .view(1, 4, 1, 1)
                    .to(device)
                )
                latents_bias = (
                    -torch.tensor(
                        [
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        ]
                    )
                    .view(1, 4, 1, 1)
                    .to(device)
                )
                samples = self.vae.decode(
                    (samples - latents_bias) / latents_scale
                ).sample
                samples = (samples + 1) / 2.0
                samples = torch.clamp(255.0 * samples, 0, 255)
                sampled_imgs[:, ch, :, :] = samples.mean(dim=1)
        # log image
        x_hat_rgb = (
            torch.stack([to_rgb(img.unsqueeze(0)) for img in sampled_imgs.cpu()])
            .squeeze()
            .view(B, 3, self.img_dim, self.img_dim)
        )
        self.logger.log_image(
            f"{split}/recons",
            images=[x_hat_rgb[0].permute(1, 2, 0).cpu().detach().numpy()],
        )

    def preprocess_input_to_enc(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.interpolate(
            x, 224 * (self.img_dim // 256), mode="bicubic"
        )
        out = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(out)
        return out

    def interpolant(
        self, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.path_type == "linear":
            alpha_t = 1 - t
            sigma_t = t
            d_alpha_t = -1
            d_sigma_t = 1
        elif self.path_type == "cosine":
            alpha_t = torch.cos(t * np.pi / 2)
            sigma_t = torch.sin(t * np.pi / 2)
            d_alpha_t = -np.pi / 2 * torch.sin(t * np.pi / 2)
            d_sigma_t = np.pi / 2 * torch.cos(t * np.pi / 2)
        else:
            raise NotImplementedError()
        return alpha_t, sigma_t, d_alpha_t, d_sigma_t

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        device = x.device

        # Build perturbation embeddings
        if self.use_precomputed_embeds:
            encoder_hidden_states = self.pert_embeddings(y)
        else:
            normed_x = self.instance_norm(x)
            encoder_hidden_states = self.disentangler(normed_x)

        if self.encoder_name == "openphenom":
            zs_all = self.encoder.encode_latent(x).view(B, C, -1, self.feature_dim)

        total_loss_denoising = 0.0
        total_loss_projection = 0.0
        time_inputs = torch.rand((B, C, 1, 1, 1)).to(device=device, dtype=x.dtype)
        for ch in range(self.channels):
            with torch.no_grad():
                # create stacked ch img
                x_channel = x[:, ch, :, :]
                x_channel = torch.stack([x_channel, x_channel, x_channel], dim=1)
                # get the guide from encoder
                if self.encoder_name == "openphenom":
                    zs = zs_all[:, ch, :, :]
                    x_channel = self.vae.encoder(x_channel)
                    x_channel = self.sample_posterior(x_channel)

                else:
                    x_channel_for_enc = self.preprocess_input_to_enc(x_channel)
                    zs = self.encoder.forward_features(x_channel_for_enc)[
                        "x_norm_patchtokens"
                    ]
                    # get vae output for stacked channel imgs
                    x_channel = self.vae.encoder(x_channel)
                    x_channel = self.sample_posterior(x_channel)

            # prep diffusion
            time_input = time_inputs[:, ch, :, :, :]
            noises = torch.randn_like(x_channel)
            alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.interpolant(time_input)

            # noised input and target velocity
            model_input = alpha_t * x_channel + sigma_t * noises
            model_target = (
                d_alpha_t * x_channel + d_sigma_t * noises
            )  # with v_prediction

            # conditioning
            channel_emb = self.channel_embeddings.weight[ch]
            channel_emb = channel_emb.unsqueeze(0).repeat(B, 1)
            channel_emb = torch.cat([encoder_hidden_states, channel_emb], dim=-1)
            model_kwargs = dict(y=channel_emb)
            # forward pass of diffusion model
            model_output, zs_tilde = self.diff_model(
                model_input, time_input.flatten(), **model_kwargs
            )
            # mse loss from velocity prediction
            total_loss_denoising += self.criterion(model_output, model_target)

            # calculate projection loss
            proj_loss = 0
            for i, (z, z_tilde) in enumerate(zip(zs, zs_tilde)):
                for j, (z_j, z_tilde_j) in enumerate(zip(z, z_tilde)):
                    # z_tilde_j = torch.nn.functional.normalize(z_tilde_j, dim=-1)
                    # z_j = torch.nn.functional.normalize(z_j, dim=-1)
                    proj_loss += torch.mean(
                        -(
                            torch.nn.functional.normalize(z_j, dim=-1)
                            * torch.nn.functional.normalize(z_tilde_j, dim=-1)
                        ).sum(dim=-1)
                    )
            # accumulate losses
            proj_loss /= len(zs) * B
            total_loss_projection += proj_loss

        loss = (
            total_loss_denoising + self.proj_coeff * total_loss_projection
        ) / self.channels  # total loss
        return loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        loss = self.forward(x, y)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        loss = self.forward(x, y)
        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        if batch_idx % 5000 == 0:
            self.sample(y[0].unsqueeze(0), split="val")
        return loss

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        loss = self.forward(x, y)
        self.log(
            "test_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return loss

    def configure_optimizers(self) -> dict:
        """Configure the optimizer and learning rate scheduler similarly to your classifier."""
        args = self.hparams.args
        params = list(self.diff_model.parameters())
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
        if args.warmup_epochs != 0:
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[args.warmup_epochs],
            )
        else:
            scheduler = cosine_scheduler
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
