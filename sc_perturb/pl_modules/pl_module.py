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


class MoleculeClassifier(pl.LightningModule):
    def __init__(self, args: DictConfig):
        super(MoleculeClassifier, self).__init__()
        # Set up initial layer: if the encoder expects 3-channel input, convert 6 channels accordingly.
        if args.encoder_type in ["vit", "mae", "resnet50"] and not args.reduce_channels:
            self.initial_layer = nn.Conv2d(
                in_channels=6, out_channels=3, kernel_size=1, stride=1
            )
        else:
            self.initial_layer = nn.Identity()
        # Initialize the encoder backbone based on the type specified in args.
        if args.encoder_type == "vit":
            configuration = ViTConfig()  # adjust configuration as needed
            self.encoder = ViTModel(configuration)
            self.encoder.pooler = None
        elif args.encoder_type == "openphenom":
            self.encoder = OpenPhenomEncoder()
            self.encoder.encoder.decoder = None
        elif args.encoder_type == "channel_agnostic_vit":
            self.encoder = vit_base_patch32_512()  # not pretrained
        elif args.encoder_type == "mae":
            self.encoder = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base")
            self.encoder.train()
            self.encoder.decoder = None
        elif args.encoder_type == "resnet50":
            self.encoder = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            self.encoder.fc = nn.Identity()
        elif args.encoder_type == "densenet":
            self.encoder = DenseNetBackbone(modify_first_layer=True)
        else:
            raise ValueError(f"Unsupported encoder type: {args.encoder_type}")

        if args.linear_classifier:
            self.classifier = nn.Linear(
                self._get_encoder_output_dim(args.img_size), args.num_classes
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(self._get_encoder_output_dim(args.img_size), 1024),
                nn.BatchNorm1d(args.projection_hidden_dim),
                nn.ReLU(),
                nn.Linear(args.projection_hidden_dim, args.projection_hidden_dim),
                nn.BatchNorm1d(args.projection_hidden_dim),
                nn.ReLU(),
                nn.Linear(args.projection_hidden_dim, args.num_classes),
            )

        self.criterion = nn.CrossEntropyLoss()
        self.cutmix_transform = CutMix(num_classes=args.num_classes, alpha=1.0)
        self.lr = args.max_lr
        self.min_lr = args.min_lr
        self.num_epochs = args.num_epochs
        self.warmup_epochs = args.warmup_epochs
        self.augment = args.augment
        self.clip_grad_norm = args.clip_grad_norm
        self.freeze_encoder = args.freeze_encoder
        self.num_classes = args.num_classes
        self.save_hyperparameters()

        if self.freeze_encoder:  # Add this flag
            self.freeze_encoder_weights()

        self = torch.compile(self)

    def freeze_encoder_weights(self):
        """Freeze the encoder layers."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def on_train_start(self):
        self.initial_layer.train()
        if self.freeze_encoder:
            self.encoder.eval()
        else:
            self.encoder.train()
        self.classifier.train()

    def on_validation_start(self):
        self.initial_layer.eval()
        self.encoder.eval()
        self.classifier.eval()

    def on_test_start(self):
        self.initial_layer.eval()
        self.encoder.eval()
        self.classifier.eval()

    def log_metrics(
        self, prefix: str, loss: torch.Tensor, top1_acc: float, top5_acc: float
    ):
        """Log metrics for train, validation, and test steps."""
        self.log(
            f"{prefix}_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            f"{prefix}_acc_top1",
            top1_acc,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            f"{prefix}_acc_top5",
            top5_acc,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def apply_augmentation(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply augmentation CutMix"""
        if self.augment and torch.rand(1).item() < 0.2:
            return self.cutmix_transform(x, y)
        return x, y

    def _process_features(self, x: torch.Tensor) -> torch.Tensor:
        """Helper to process features based on the encoder type."""
        if isinstance(self.encoder, ViTModel):
            return self.encoder(x).last_hidden_state.mean(dim=1)
        elif isinstance(self.encoder, OpenPhenomEncoder):
            return self.encoder(x)
        elif isinstance(self.encoder, vit.VisionTransformer):
            return self.encoder(x)
        elif isinstance(self.encoder, ViTMAEForPreTraining):
            return self.encoder.vit(x).last_hidden_state.mean(dim=1)
        elif isinstance(self.encoder, models.ResNet):
            return self.encoder(x)
        elif isinstance(self.encoder, DenseNetBackbone):
            return self.encoder(x)
        else:
            raise ValueError("Unknown encoder type")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial_layer(x)
        if self.freeze_encoder:
            with torch.no_grad():
                features = self._process_features(x)
        else:
            features = self._process_features(x)
        return self.classifier(features)

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        x, y = self.apply_augmentation(x, y)
        y_hat = self(x)
        loss = self.criterion(y_hat, y)

        top1_acc, top5_acc = self.compute_metrics(y_hat, y)
        self.log_metrics("train", loss, top1_acc, top5_acc)
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)

        top1_acc, top5_acc = self.compute_metrics(y_hat, y)
        self.log_metrics("val", loss, top1_acc, top5_acc)
        return loss

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)

        top1_acc, top5_acc = self.compute_metrics(y_hat, y)
        self.log_metrics("test", loss, top1_acc, top5_acc)
        return loss

    def configure_optimizers(self) -> optim.Optimizer:
        if self.hparams.args.optimizer_type == "sgd":
            self.optimizer = optim.SGD(
                self.parameters(),
                lr=self.lr,
                momentum=0.9,
                weight_decay=self.hparams.args.weight_decay,
            )
        elif self.hparams.args.optimizer_type == "adamw":
            fused_avail = "fused" in inspect.signature(torch.optim.AdamW).parameters
            self.optimizer = optim.AdamW(
                self.parameters(),
                lr=self.lr,
                betas=(self.hparams.args.betas[0], self.hparams.args.betas[1]),
                eps=self.hparams.args.eps,
                weight_decay=self.hparams.args.weight_decay,
                fused=fused_avail,
            )
        elif self.hparams.args.optimizer_type == "lion":
            self.optimizer = Lion(
                self.parameters(),
                lr=self.lr,
                betas=(self.hparams.args.betas[0], self.hparams.args.betas[1]),
                use_triton=True,
                weight_decay=self.hparams.args.weight_decay,
            )

        # scheduler
        # Define the linear warmup and cosine decay schedulers
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,  # Start at 1% of the learning rate
            total_iters=self.warmup_epochs,  # 5 epochs of warmup
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs - self.warmup_epochs,  # Remaining epochs after warmup
            eta_min=self.min_lr,  # Minimum learning rate
        )

        # Combine the schedulers sequentially
        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.warmup_epochs],  # Switch to cosine decay after 5 epochs
        )
        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer):
        # for name, param in self.named_parameters():
        #     if param.requires_grad and param.grad is None:
        #         print(f"Parameter {name} is trainable but not used in the computation graph.")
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
        # Log the learning rate
        self.log(
            "lr",
            optimizer.param_groups[0]["lr"],
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            sync_dist=True,
        )

    def _get_encoder_output_dim(self, img_size: Tuple[int, int]) -> int:
        """Compute the feature dimension of the encoder dynamically."""
        dummy_img = torch.ones(1, *img_size, device=self.device)  # Batch size = 1
        dummy_img = self.initial_layer(dummy_img)
        with torch.no_grad():
            features = self._process_features(dummy_img)
        return features.shape[1]

    def compute_metrics(
        self, y_hat: torch.Tensor, y: torch.Tensor
    ) -> Tuple[float, float]:
        # calculate metrics checking if cutmix applied
        if y.ndimension() == 2:
            y = y.argmax(dim=1)

        top1_acc = (y_hat.argmax(dim=1) == y).float().mean()
        top5_acc = (
            (y_hat.topk(5, dim=1).indices == y.unsqueeze(1)).any(dim=1).float().mean()
        )
        return top1_acc, top5_acc


class PerturbationContrastiveModule(pl.LightningModule):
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
        super(PerturbationContrastiveModule, self).__init__()

        # Set up initial layer: if the encoder expects 3-channel input, convert 6 channels accordingly.
        if args.encoder_type in ["vit", "mae", "resnet50"] and not args.reduce_channels:
            self.initial_layer = nn.Conv2d(
                in_channels=6, out_channels=3, kernel_size=1, stride=1
            )
        else:
            self.initial_layer = nn.Identity()

        # Initialize the encoder backbone based on the type specified in args.
        if args.encoder_type == "vit":
            configuration = ViTConfig()  # adjust configuration as needed
            self.encoder = ViTModel(configuration)
            self.encoder.pooler = None
        elif args.encoder_type == "openphenom":
            self.encoder = OpenPhenomEncoder()
            self.encoder.encoder.decoder = None
        elif args.encoder_type == "channel_agnostic_vit":
            self.encoder = vit_base_patch32_512()  # not pretrained
        elif args.encoder_type == "mae":
            self.encoder = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base")
            self.encoder.train()
            self.encoder.decoder = None
        elif args.encoder_type == "resnet50":
            self.encoder = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            self.encoder.fc = nn.Identity()
        elif args.encoder_type == "densenet":
            self.encoder = DenseNetBackbone(modify_first_layer=True)
        else:
            raise ValueError(f"Unsupported encoder type: {args.encoder_type}")

        # Projection head: maps encoder features to a space where contrastive loss is applied.
        encoder_output_dim = self._get_encoder_output_dim(args.img_size)
        self.projection_head = nn.Sequential(
            nn.Linear(encoder_output_dim, args.projection_dim),
            nn.ReLU(),
            nn.Linear(args.projection_dim, args.projection_dim),
        )
        self.temperature = args.temperature
        self.moco = args.moco
        self.cross_entropy_warmup = args.cross_entropy_warmup
        self.num_classes = args.num_classes

        if self.moco:
            # Initialize the queue with dummy values.
            self.register_buffer(
                "queue_feats", torch.randn(args.queue_size, args.projection_dim)
            )
            self.register_buffer(
                "queue_labels", torch.zeros(args.queue_size, dtype=torch.long)
            )
            # Initialize a boolean mask to track valid entries; all start as False.
            self.register_buffer(
                "queue_mask", torch.zeros(args.queue_size, dtype=torch.bool)
            )
            self.queue_ptr = 0
            self.queue_size = args.queue_size

        if self.cross_entropy_warmup:
            self.criterion_ce = nn.CrossEntropyLoss()
            self.linear_head = nn.Linear(args.projection_dim, args.num_classes)

        self.criterion = SupervisedContrastiveLoss(
            temperature=self.temperature, moco=self.moco
        )
        self.freeze_encoder = args.freeze_encoder
        self.clip_grad_norm = args.clip_grad_norm

        if self.freeze_encoder:
            self.freeze_encoder_weights()

        self.save_hyperparameters()
        self = torch.compile(self)

    def freeze_encoder_weights(self):
        """Freeze the encoder layers if specified."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def _process_features(self, x: torch.Tensor) -> torch.Tensor:
        """Helper to process features based on the encoder type."""
        if isinstance(self.encoder, ViTModel):
            return self.encoder(x).last_hidden_state.mean(dim=1)
        elif isinstance(self.encoder, OpenPhenomEncoder):
            return self.encoder(x)
        elif isinstance(self.encoder, vit.VisionTransformer):
            return self.encoder(x)
        elif isinstance(self.encoder, ViTMAEForPreTraining):
            return self.encoder.vit(x).last_hidden_state.mean(dim=1)
        elif isinstance(self.encoder, models.ResNet):
            return self.encoder(x)
        elif isinstance(self.encoder, DenseNetBackbone):
            return self.encoder(x)
        else:
            raise ValueError("Unknown encoder type")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: applies initial layer, encoder, then the projection head.
        """
        x = self.initial_layer(x)
        if self.freeze_encoder:
            with torch.no_grad():
                features = self._process_features(x)
        else:
            features = self._process_features(x)
        embedding = self.projection_head(features)
        return embedding

    @torch.no_grad()
    def _dequeue_and_enqueue(self, embeddings: torch.Tensor, labels: torch.Tensor):
        """
        Updates the queue with the current embeddings and labels, marking the updated entries as valid.
        Handles wrap-around if the current batch doesn't fit at the end of the queue.
        """
        batch_size = embeddings.shape[0]
        device = embeddings.device
        ptr = int(self.queue_ptr)

        if ptr + batch_size > self.queue_size:
            # Calculate how many entries we can fill until the end of the queue.
            first_part = self.queue_size - ptr
            second_part = batch_size - first_part

            self.queue_feats[ptr:] = embeddings[:first_part].to(device)
            self.queue_labels[ptr:] = labels[:first_part].to(device)
            self.queue_mask[ptr:] = True  # mark these entries as valid

            self.queue_feats[:second_part] = embeddings[first_part:].to(device)
            self.queue_labels[:second_part] = labels[first_part:].to(device)
            self.queue_mask[:second_part] = True
        else:
            self.queue_feats[ptr : ptr + batch_size] = embeddings.to(device)
            self.queue_labels[ptr : ptr + batch_size] = labels.to(device)
            self.queue_mask[ptr : ptr + batch_size] = True

        # Update pointer modulo queue_size.
        self.queue_ptr = (ptr + batch_size) % self.queue_size

    def compute_ce_loss(self, embeddings, y):
        logits = self.linear_head(embeddings)
        loss_ce = self.criterion_ce(logits, y)
        return loss_ce

    def compute_contrastive_metrics(self, embeddings, y, batch_idx):
        if self.moco:
            loss, positives_sum, avg_intra_sim, avg_inter_sim = self.criterion(
                embeddings, y, self.queue_feats, self.queue_labels, self.queue_mask
            )
            self._dequeue_and_enqueue(embeddings.detach().clone(), y)
            if (self.queue_mask.sum() == self.queue_size) and batch_idx % 1000 == 0:
                plot_queue_umap(
                    self.queue_feats.detach().cpu().numpy(),
                    self.queue_labels.detach().cpu().numpy(),
                    self.num_classes,
                    self.global_step,
                    self.logger,
                    pick=10,
                )
                metrics = {
                    "min_nof_positives": positives_sum.min(),
                    "max_nof_positives": positives_sum.max(),
                    "avg_intra_sim": avg_intra_sim,
                    "avg_inter_sim": avg_inter_sim,
                }
            else:
                metrics = {}
        else:
            loss, _, _, _ = self.criterion(embeddings, y)
            metrics = {}
        return loss, metrics

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        embeddings = self.forward(x)
        if (
            self.cross_entropy_warmup
            and self.current_epoch < self.hparams.args.warmup_epochs
        ):
            loss = self.compute_ce_loss(embeddings, y)
            self.log(
                "train_loss_ce",
                loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
        else:
            loss, metrics = self.compute_contrastive_metrics(embeddings, y, batch_idx)
            self.log(
                "train_loss",
                loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
            for metric_name, value in metrics.items():
                self.log(
                    metric_name,
                    value,
                    on_step=True,
                    on_epoch=False,
                    prog_bar=False,
                    sync_dist=True,
                )

        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        """
        Validation step for contrastive learning.

        The input batch is (X, y) where X is a batch of images and y is a batch of perturbation labels.
        Images with the same perturbation (same label) are treated as positives.
        """
        x, y = batch  # x: [B, 6, H, W], y: [B]

        # Compute embeddings from the encoder + projection head
        embeddings = self.forward(x)  # [B, D]
        if (
            self.cross_entropy_warmup
            and self.current_epoch < self.hparams.args.warmup_epochs
        ):
            logits = self.linear_head(embeddings)
            loss_ce = self.criterion_ce(logits, y)
            with torch.no_grad():
                # Compute supervised contrastive loss within batch
                loss, _, _, _ = self.criterion.contrast_helper(
                    embeddings, y, embeddings, y, remove_self=True
                )
            self.log(
                "val_loss_ce",
                loss_ce,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
        else:
            if self.moco:
                # Compute MoCo loss using the current batch and the queue
                loss, _, _, _ = self.criterion(
                    embeddings, y, self.queue_feats, self.queue_labels, self.queue_mask
                )
            else:
                # Compute supervised contrastive loss within batch
                loss, _, _, _ = self.criterion(embeddings, y)

        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        """
        Test step for contrastive learning.

        The input batch is (X, y) where X is a batch of images and y is a batch of perturbation labels.
        Images with the same perturbation (same label) are treated as positives.
        """
        x, y = batch  # x: [B, 6, H, W], y: [B]
        embeddings = self.forward(x)  # [B, D]
        if self.moco:
            loss, _, _, _ = self.criterion(
                embeddings, y, self.queue_feats, self.queue_labels, self.queue_mask
            )
        else:
            loss, _, _, _ = self.criterion(embeddings, y)

        self.log(
            "test_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def configure_optimizers(self) -> dict:
        """Configure the optimizer and learning rate scheduler similarly to your classifier."""
        args = self.hparams.args
        if args.optimizer_type == "sgd":
            optimizer = optim.SGD(
                self.parameters(),
                lr=args.max_lr,
                momentum=0.9,
                weight_decay=args.weight_decay,
            )
        elif args.optimizer_type == "adamw":
            fused_avail = "fused" in inspect.signature(optim.AdamW).parameters
            optimizer = optim.AdamW(
                self.parameters(),
                lr=args.max_lr,
                betas=(args.betas[0], args.betas[1]),
                eps=args.eps,
                weight_decay=args.weight_decay,
                fused=fused_avail,
            )
        elif args.optimizer_type == "lion":
            optimizer = Lion(
                self.parameters(),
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

    def _get_encoder_output_dim(self, img_size: tuple) -> int:
        """
        Compute the output dimension of the encoder dynamically using a dummy input.
        """
        # Create a dummy input on the current device
        dummy_img = torch.ones(1, *img_size, device=self.device)
        dummy_img = self.initial_layer(dummy_img)
        with torch.no_grad():
            features = self._process_features(dummy_img)
        return features.shape[1]
