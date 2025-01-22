import torch
import torch.nn as nn
from transformers import AutoModel

""" Reference for patching: https://huggingface.co/recursionpharma/OpenPhenom/blob/main/RxRx3-core_inference.ipynb
"""


class OpenPhenomEncoder(nn.Module):
    def __init__(self, return_channelwise_embeddings: bool = False):
        super(OpenPhenomEncoder, self).__init__()

        self.encoder = AutoModel.from_pretrained(
            "recursionpharma/OpenPhenom", trust_remote_code=True
        )
        self.encoder.return_channelwise_embeddings = return_channelwise_embeddings
        self.patch_size = 256

        # remove unused modules
        self.encoder.decoder = None
        self.encoder.encoder_decoder_proj = None
        self.encoder.decoder_pred = None
        self.encoder.encoder.vit_backbone.fc_norm = None


    def iter_border_patches(self, width: int, height: int, patch_size: int):

        x_start, x_end, y_start, y_end = (0, width, 0, height)

        for x in range(x_start, x_end - patch_size + 1, patch_size):
            for y in range(y_start, y_end - patch_size + 1, patch_size):
                yield x, y

    def patch_image(self, image_array: torch.Tensor) -> torch.Tensor:
        _, width, height = image_array.shape
        output_patches = []
        for x, y in self.iter_border_patches(width, height, self.patch_size):
            patch = image_array[
                :, y : y + self.patch_size, x : x + self.patch_size
            ].clone()
            output_patches.append(patch)

        output_patches = torch.stack(output_patches)
        return output_patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        n_crops = (H // self.patch_size) * (W // self.patch_size)
        x = torch.vstack(
            [self.patch_image(i) for i in x]
        )  # convert to 4 256x256 patches
        out = self.encoder.predict(x)
        out = out.view(B, n_crops, out.shape[1]).mean(
            dim=1
        )  # average over 4 256x256 crops per image
        return out
