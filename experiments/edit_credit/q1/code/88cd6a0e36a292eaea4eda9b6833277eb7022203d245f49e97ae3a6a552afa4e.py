import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out, C, H, W, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = ((b * C + c) * H) * W
    offs = tl.arange(0, BLOCK)
    mask = offs < (H * W)
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    m = tl.sum(x) / (H * W)
    mean = tl.load(Mean)
    tl.store(Out + (b * C + c), m + mean)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        channels = shape[1]
        height = shape[2]
        width = shape[3]
        out = torch.empty((batch, channels), dtype=x.dtype, device=x.device)
        grid = (batch, channels)
        _flatten_mean_kernel[grid](x, self.mean, out, channels, height, width,
                                   BLOCK=max(16, triton.next_power_of_2(height * width)))
        return out
