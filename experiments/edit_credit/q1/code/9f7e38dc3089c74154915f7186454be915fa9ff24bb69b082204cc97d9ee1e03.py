import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(X, H, add_scalar, TOTAL,
                      NBINS, BLOCK_SIZE: tl.constexpr):
    # H: float64 histogram tensor, shape (NBINS,), initialized to 1.0
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < TOTAL
    x = tl.load(X + offs, mask=m, other=1000.0)
    v = x + add_scalar
    # replicate torch.histc binning over [0,1]
    scaled = (v - 0.0) * (float(NBINS)) / (1.0 - 0.0)
    bint = tl.floor(scaled).to(tl.int32)
    in_range = (v >= 0.0) & (v <= 1.0) & m
    bin_clamped = tl.minimum(bint, NBINS - 1)
    bin_clamped = tl.maximum(bin_clamped, 0)
    for b in tl.static_range(NBINS):
        mm = (bin_clamped == b) & in_range
        cnt = tl.sum(mm.to(tl.int32)).to(tl.float64)
        if cnt > 0:
            tl.atomic_add(H + b, cnt)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar
        self.nb = 10

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        NBINS = self.nb
        BLOCK_SIZE = 1024
        max_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (max_blocks,)
        H = torch.full((NBINS,), 1.0, dtype=torch.float64, device=x.device)
        X = x.view(-1)
        _add_histc_kernel[grid](X, H, float(self.add_scalar), numel, NBINS,
                                BLOCK_SIZE=BLOCK_SIZE)
        return H
