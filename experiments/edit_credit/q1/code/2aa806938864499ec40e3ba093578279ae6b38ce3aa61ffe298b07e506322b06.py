import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(X, OUT,
                       clip_min, clip_max,
                       NBINS,
                       xnumel,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < xnumel

    xr = tl.load(X + offs, mask=mask)
    # clip
    xc = tl.maximum(tl.minimum(xr, clip_max), clip_min)

    # histc binning: index = floor((v - min) / (max - min) * bins), clamp to [0, bins-1]
    # handle max==min edge
    rng = clip_max - clip_min
    # use where to avoid div by zero; if rng==0 all to bin 0? torch.histc with min==max undefined; assume rng>0
    scaled = (xc - clip_min) / rng * NBINS
    idx = tl.floor(scaled).to(tl.int32)
    idx = tl.minimum(tl.maximum(idx, 0), NBINS - 1)

    # accumulate via atomics
    tl.atomic_add(OUT + idx, 1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.bins = bins

    def forward(self, x):
        clip_min = float(self.clip_min)
        clip_max = float(self.clip_max)
        bins = int(self.bins)

        dev = x.device
        out = torch.zeros((bins,), device=dev, dtype=torch.float32)

        xcont = x.contiguous()
        xnumel = xcont.numel()

        BLOCK_SIZE = 1024
        # grid over elements; each program handles BLOCK_SIZE elements
        # use enough programs; loop not needed if grid covers, but keep grid bounded
        # number of programs needed = ceil(xnumel / BLOCK_SIZE)
        nprog = triton.cdiv(xnumel, BLOCK_SIZE)
        # cap grid to avoid huge; but xnumel small here. Keep as is but ensure <=65535
        if nprog > 65535:
            nprog = 65535
        _clip_histc_kernel[(nprog,)](
            xcont, out,
            clip_min, clip_max,
            bins,
            xnumel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
