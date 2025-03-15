import copy
from pytorch_lightning.callbacks import Callback
import torch


class EMAWeightUpdate(Callback):
    def __init__(self, decay=0.999):
        super().__init__()
        self.decay = decay
        self.ema_model = None

    def on_fit_start(self, trainer, pl_module):
        # Create a copy of the model for EMA tracking
        self.ema_model = copy.deepcopy(pl_module.shared_unet)
        for param in self.ema_model.parameters():
            param.requires_grad = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Update EMA weights
        with torch.no_grad():
            ema_params = list(self.ema_model.parameters())
            model_params = list(pl_module.shared_unet.parameters())
            for ema_p, model_p in zip(ema_params, model_params):
                ema_p.data = ema_p.data * self.decay + model_p.data * (1.0 - self.decay)

    def apply_ema_weights(self, pl_module):
        """Optionally call this before sampling to copy EMA weights to your U-Net."""
        pl_module.shared_unet.load_state_dict(self.ema_model.state_dict())
