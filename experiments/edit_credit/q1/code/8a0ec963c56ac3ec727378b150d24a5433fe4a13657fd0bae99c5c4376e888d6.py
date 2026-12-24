import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)

    def forward(self, x):
        x = self.padding(x)
        x = x.transpose(1, -1)  # transpose the dimensions for layer norm
        x = self.layer_norm(x)
        x = x.transpose(1, -1)  # transpose the dimensions back
        return x
