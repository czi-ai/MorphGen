import copy

import torch
from pytorch_lightning.callbacks import Callback


class EMAWeightUpdate(Callback):
    def __init__(self, decay=0.999):
        super().__init__()
        self.decay = decay
        self.ema_model = None

    def on_fit_start(self, trainer, pl_module):
        """Initialize the EMA model on CPU as a copy of pl_module.shared_unet."""
        self.ema_model = copy.deepcopy(pl_module.shared_unet).cpu()
        for p in self.ema_model.parameters():
            p.requires_grad = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Update EMA weights on CPU at the end of each train batch."""
        with torch.no_grad():
            ema_params = list(self.ema_model.parameters())
            model_params = list(pl_module.shared_unet.parameters())
            for ema_p, model_p in zip(ema_params, model_params):
                model_cpu = model_p.detach().cpu()
                ema_p.mul_(self.decay).add_(model_cpu, alpha=1.0 - self.decay)

    # ------------------------------
    # S A V E
    # ------------------------------
    def on_save_checkpoint(self, trainer, pl_module, checkpoint: dict) -> None:
        """
        Called by Lightning *after* creating the checkpoint `dict`.
        We inject our EMA weights into `checkpoint["ema_state"]`.
        """
        checkpoint["ema_state"] = self.ema_model.state_dict()

    # ------------------------------
    # L O A D
    # ------------------------------
    def on_load_checkpoint(self, trainer, pl_module, checkpoint: dict) -> None:
        """
        Called by Lightning *before* the checkpoint is loaded into the model.
        We retrieve `ema_state` from `checkpoint` and store it in `self.ema_model`.
        """
        if "ema_state" in checkpoint:
            if self.ema_model is None:
                # Create the EMA model if not exist
                self.ema_model = copy.deepcopy(pl_module.shared_unet).cpu()
                for p in self.ema_model.parameters():
                    p.requires_grad = False
            self.ema_model.load_state_dict(checkpoint["ema_state"], strict=True)
        else:
            print("No EMA state found in checkpoint.")

    def apply_ema_weights(self, pl_module):
        """
        Optional: call this if you want to use the EMA weights for sampling/inference.
        """
        pl_module.shared_unet.load_state_dict(self.ema_model.state_dict())
