import math
from typing import Optional

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel


class WeightInflatedUNet2DConditionModel(nn.Module):
    def __init__(
        self,
        model_id: Optional[str] = "CompVis/stable-diffusion-v1-4",
        new_in_channels: Optional[int] = 384,
        new_out_channels: Optional[int] = 384,
        pretrained: Optional[bool] = True,
    ):
        """
        Loads a pretrained UNet2DConditionModel and inflates its first (conv_in)
        and last (conv_out) convolution layers to handle new channel dimensions.

        Args:
            model_id (str): The pretrained model identifier.
            new_in_channels (int): Desired number of input channels (e.g., 384).
            new_out_channels (int): Desired number of output channels (e.g., 384).
        """
        super().__init__()
        self.new_in_channels = new_in_channels
        self.new_out_channels = new_out_channels
        if pretrained:
            self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
            self.inflate_conv_layers()
        else:
            config = UNet2DConditionModel.load_config(model_id, subfolder="unet")
            config["in_channels"] = new_in_channels
            config["out_channels"] = new_out_channels
            self.unet = UNet2DConditionModel.from_config(config)

    def inflate_conv_layers(self):
        # --- Inflate conv_in ---
        # Original conv_in: Conv2d(4, 320, kernel_size=3, stride=1, padding=1)
        orig_conv_in = self.unet.conv_in
        inflation_factor_in = (
            self.new_in_channels // orig_conv_in.in_channels
        )  # e.g., 384 // 4 = 96

        new_conv_in = nn.Conv2d(
            in_channels=self.new_in_channels,
            out_channels=orig_conv_in.out_channels,
            kernel_size=orig_conv_in.kernel_size,
            stride=orig_conv_in.stride,
            padding=orig_conv_in.padding,
        )

        with torch.no_grad():
            # Repeat weights along the input channel dimension and scale by 1/sqrt(inflation_factor)
            inflated_weight_in = orig_conv_in.weight.repeat(
                1, inflation_factor_in, 1, 1
            ) / math.sqrt(inflation_factor_in)
            new_conv_in.weight.copy_(inflated_weight_in)
            if orig_conv_in.bias is not None:
                new_conv_in.bias.copy_(orig_conv_in.bias)

        self.unet.conv_in = new_conv_in

        # --- Inflate conv_out ---
        # Original conv_out: Conv2d(320, 4, kernel_size=3, stride=1, padding=1)
        orig_conv_out = self.unet.conv_out
        inflation_factor_out = (
            self.new_out_channels // orig_conv_out.out_channels
        )  # e.g., 384 // 4 = 96

        new_conv_out = nn.Conv2d(
            in_channels=orig_conv_out.in_channels,
            out_channels=self.new_out_channels,
            kernel_size=orig_conv_out.kernel_size,
            stride=orig_conv_out.stride,
            padding=orig_conv_out.padding,
        )

        with torch.no_grad():
            # Repeat weights along the output channel dimension and scale accordingly
            inflated_weight_out = orig_conv_out.weight.repeat(
                inflation_factor_out, 1, 1, 1
            ) / math.sqrt(inflation_factor_out)
            new_conv_out.weight.copy_(inflated_weight_out)
            if orig_conv_out.bias is not None:
                new_conv_out.bias.copy_(orig_conv_out.bias.repeat(inflation_factor_out))

        self.unet.conv_out = new_conv_out

    def forward(self, x, timesteps, encoder_hidden_states, **kwargs):
        """
        Forward pass through the UNet. This method simply passes through the inputs
        to the underlying UNet.
        """
        return self.unet(x, timesteps, encoder_hidden_states, **kwargs)


if __name__ == "__main__":
    # Example usage
    model = WeightInflatedUNet2DConditionModel(model_id="CompVis/stable-diffusion-v1-4")
    print(model)
    x = torch.randn(32, 384, 16, 16)  # B x C x H x W
    timesteps = torch.randint(0, 100, (32,))
    encoder_hidden_states = torch.randn(32, 100, 768)
    output = model(x, timesteps, encoder_hidden_states, return_dict=False)[0]
    print(output.shape)
