import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_dim1_kernel(X, Y, Mean, C, H, W,
                              TILE: tl.constexpr):
    # one program per (b, h, w) element of the output
    pid = tl.program_id(0)
    HW = H * W
    b = pid // HW
    r = pid % HW
    h = r // W
    w = r % W

    offs = tl.arange(0, TILE)
    mask = offs < C
    base = (b * C + h) * (W * C) + w * C
    val = tl.load(X + base + offs, mask=mask, other=0.0)
    mean = tl.sum(val) / C
    res = mean + tl.load(Mean)
    tl.store(Y + pid, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        mean_dim = self.mean_dim
        if mean_dim == 1:
            B, C, H, W = x.shape
            y = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
            grid = (B * H * W,)
            _flatten_mean_dim1_kernel[grid](x, y, self.mean, C, H, W, TILE=32)
            return y
        xf = x.reshape(-1)
        out = torch.mean(xf, dim=mean_dim)
        return out + self.mean
