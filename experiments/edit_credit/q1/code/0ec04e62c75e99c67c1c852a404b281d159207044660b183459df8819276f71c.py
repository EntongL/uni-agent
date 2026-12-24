import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(x_ptr, mask_ptr, idx_ptr, threshold,
                       R: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, R)
    base = row * R + offs
    x = tl.load(x_ptr + base)
    tl.store(mask_ptr + base, x >= threshold)
    # stable ascending argsort along the last (only) dim == torch.argsort(x, dim=-1)
    idx = tl.argsort(x)
    tl.store(idx_ptr + base, idx)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, R = x.shape
        mask = torch.empty((B, R), device=x.device, dtype=torch.bool)
        idx = torch.empty((B, R), device=x.device, dtype=torch.int32)
        _ge_argsort_kernel[(B,)](x, mask, idx, self.threshold, R=R)
        return mask, idx.to(torch.int64)
