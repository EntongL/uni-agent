import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Replicates reference: x = PReLU(x, weight=0.25); x = Softplus(x, beta=1, threshold=20)
#
# PReLU (single scalar weight a=0.25):
#   y = max(x, 0) + a * min(x, 0)   ==  x      if x >= 0
#                                   ==  a * x   if x <  0
#
# Softplus (beta=1, threshold=20):
#   ret = log(1 + exp(x))          if x <= threshold
#   ret = x                        if x >  threshold

_PRELU_A = 0.25
_SP_BETA = 1.0
_SP_THRESH = 20.0


@triton.jit
def _prelu_softplus_contig_kernel(X, Y, n_elements, chunk_elems,
                                  PRELU_A, SP_BETA, SP_THRESH,
                                  TILE: tl.constexpr):
    # Contiguous persistent tiling tuned for Ascend DRAM: program p owns the
    # contiguous half-open element range [p*chunk_elems, (p+1)*chunk_elems) and
    # walks it in TILE-sized steps. Large contiguous per-program spans give the
    # NPU long, well-aligned DRAM bursts for this memory-bound elementwise op.
    p0 = tl.program_id(0)
    seg_begin = p0 * chunk_elems
    seg_end = tl.minimum(seg_begin + chunk_elems, n_elements)

    o = seg_begin
    while o < seg_end:
        offs = o + tl.arange(0, TILE)
        m = offs < seg_end
        xb = tl.load(X + offs, mask=m)
        xf = xb.to(tl.float32)
        xf = tl.where(xf >= 0.0, xf, PRELU_A * xf)          # PReLU a=0.25
        z = SP_BETA * xf
        ax = tl.abs(z)
        z_pos = tl.maximum(z, 0.0)
        log1pexp = (z_pos + tl.log(tl.exp(-ax) + 1.0)) / SP_BETA
        sp_val = tl.where(xf > SP_THRESH, xf / SP_BETA, log1pexp)  # Softplus
        tl.store(Y + offs, sp_val.to(xb.dtype), mask=m)
        o += TILE


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        n = x.numel()

        TILE = 8192
        NUM_PROGS = 256                       # fixed grid, loop tiles inside
        chunk_elems = (n + NUM_PROGS - 1) // NUM_PROGS
        chunk_elems = ((chunk_elems + TILE - 1) // TILE) * TILE  # whole tiles/seg
        _prelu_softplus_contig_kernel[(NUM_PROGS,)](
            x, out, n, chunk_elems,
            _PRELU_A, _SP_BETA, _SP_THRESH,
            TILE=TILE,
        )
        return out
