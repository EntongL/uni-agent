import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(X, C, add_scalar, TOTAL, scale, lastbin,
                      NBINS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # C: float32 histogram scratch, shape (NBINS,), zero-initialized.
    # Per-bin counts are tiny integers, exactly representable in float32.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < TOTAL
    x = tl.load(X + offs, mask=m, other=1000.0)
    v = x + add_scalar
    # replicate torch.histc binning over [0,1]; scale = NBINS/(max-min)
    scaled = (v - 0.0) * scale
    bint = tl.floor(scaled).to(tl.int32)
    in_range = (v >= 0.0) & (v <= 1.0) & m
    bin_clamped = tl.minimum(bint, lastbin)
    bin_clamped = tl.maximum(bin_clamped, 0)
    for b in tl.static_range(NBINS):
        mm = (bin_clamped == b) & in_range
        cnt = tl.sum(mm.to(tl.float32))
        if cnt > 0:
            tl.atomic_add(C + b, cnt)


@triton.jit
def _finalize_kernel(C, H, NBINS: tl.constexpr):
    # H (float64) = (C + 1.0); f32 counts -> f64 then +1.0
    offs = tl.arange(0, NBINS)
    c = tl.load(C + offs)  # float32
    h = c.to(tl.float64) + 1.0
    tl.store(H + offs, h)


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
        C = torch.zeros((NBINS,), dtype=torch.float32, device=x.device)
        H = torch.empty((NBINS,), dtype=torch.float64, device=x.device)
        X = x.view(-1)
        scale = float(NBINS) / 1.0
        lastbin = NBINS - 1
        _add_histc_kernel[grid](X, C, float(self.add_scalar), numel, scale,
                                lastbin, NBINS, BLOCK_SIZE=BLOCK_SIZE)
        _finalize_kernel[(1,)](C, H, NBINS)
        return H
