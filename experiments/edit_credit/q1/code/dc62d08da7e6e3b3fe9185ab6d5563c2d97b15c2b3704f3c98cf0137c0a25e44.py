import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, boundaries):
        super().__init__()
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        x = self.pixel_shuffle(x)
        x = torch.bucketize(x, self.boundaries)
        return x
