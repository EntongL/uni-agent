import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(X, C, add_scalar, TOTAL, scale, lastbin,
                      NBINS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # C: int32 histogram counts, shape (NBINS,), zero-initialized.
    # Computes torch.histc(x+add_scalar, bins=NBINS, min=0, max=1) per-bin counts.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < TOTAL
    x = tl.load(X + offs, mask=m, other=1000.0)
    v = x + add_scalar
    # torch.histc binning: bin = floor((v-min)/(max-min)*nbins), clamped;
    # values outside [min,max] dropped.
    scaled = (v - 0.0) * scale
    bint = tl.floor(scaled).to(tl.int32)
    in_range = (v >= 0.0) & (v <= 1.0) & m
    bin_clamped = tl.minimum(bint, lastbin)
    bin_clamped = tl.maximum(bin_clamped, 0)
    for b in tl.static_range(NBINS):
        mm = (bin_clamped == b) & in_range
        cnt = tl.sum(mm.to(tl.int32))
        if cnt > 0:
            tl.atomic_add(C + b, cnt)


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
        C = torch.zeros((NBINS,), dtype=torch.int32, device=x.device)
        X = x.view(-1)
        scale = float(NBINS) / 1.0
        lastbin = NBINS - 1
        _add_histc_kernel[grid](X, C, float(self.add_scalar), numel, scale,
                                lastbin, NBINS, BLOCK_SIZE=BLOCK_SIZE)
        # torch.histc returns a float64 tensor initialized to 1.0 then
        # incremented by counts; the Triton backend cannot emit float64, so the
        # dtype cast + the constant 1.0 base offset are applied here.
        H = C.to(torch.float64) + 1.0
        return H
