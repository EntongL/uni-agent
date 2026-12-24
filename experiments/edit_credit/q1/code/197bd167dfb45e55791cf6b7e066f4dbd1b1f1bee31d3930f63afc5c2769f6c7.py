import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, boundaries):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        B, Cin, H, W = x.shape
        r = self.upscale_factor
        C = Cin // (r * r)
        ps = torch.nn.functional.pixel_shuffle(x, r)
        idx = torch.bucketize(ps, self.boundaries)
        out = torch.empty(
            (B, C, r * H, r * W), dtype=torch.int64, device=x.device
        )
        out.copy_(idx)
        return out
