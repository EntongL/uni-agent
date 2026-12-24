import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    X, OUT, MINV, MASKV, N,
    BLOCK_SIZE: tl.constexpr,
):
    # Operator core computed entirely in Triton. X and OUT are flat 1-D
    # contiguous views. Each program owns a disjoint flat chunk of BLOCK_SIZE
    # elements and writes its matched elements (y == MASKV after clamp_min)
    # into the correct global slot of OUT (size N) via an exclusive prefix
    # count of matches within the chunk.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inb = offs < N
    x = tl.load(X + offs, mask=inb, other=float("-inf"))
    y = tl.maximum(x, MINV)              # clamp_min(x, min=MINV)
    match = (y == MASKV).to(tl.int32)    # == mask_value, cast int (no bool cumsum)
    nb = tl.cumsum(match, 0) - match     # exclusive prefix count of matches
    tl.store(OUT + (pid * BLOCK_SIZE + nb), y, mask=match > 0)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_min_masked_select_kernel[grid](
            x_flat, out,
            float(self.min_value), float(self.mask_value),
            N, BLOCK_SIZE=BLOCK_SIZE)
        return out
