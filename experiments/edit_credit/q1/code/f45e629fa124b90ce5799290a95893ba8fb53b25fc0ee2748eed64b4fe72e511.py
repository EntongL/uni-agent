import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    B, C, H, W,
):
    # input layout: [B, C, H, W]
    # flatten -> [B, C, H*W]; mean over dim 1 (the C axis)
    # out shape [B]
    b = tl.program_id(0)
    hw = H * W
    total = 0.0
    for c in range(C):
        base = (b * C + c) * hw
        for hw_idx in range(0, hw):
            v = tl.load(x_ptr + base + hw_idx)
            total += v
    res = total / C
    m = tl.load(mean_ptr)
    tl.store(out_ptr + b, res + m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim=1):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        _flatten_mean_kernel[(B,)](
            x, out, self.mean,
            B, C, H, W,
        )
        return out
