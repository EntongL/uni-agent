import torch
import torch.nn as nn
import triton
import triton.language as tl


# Softplus (torch defaults: beta=1.0, threshold=20.0) then scale by constant multiplier.
# Single fused elementwise Triton pointer kernel over a flattened view of the operand.
# One program per output tile; exactly one launch site.
@triton.jit
def _softplus_mul_fused(X, OUT, n_elements, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # numerically-stable softplus: max(x,0) + log(1 + exp(-abs(x)))
    ax = tl.abs(x)
    logterm = tl.log(1.0 + tl.exp(-ax))
    sp = tl.where(x > 0.0, x + logterm, logterm)
    # torch softplus linear region for beta*x > threshold
    sp = tl.where(x > 20.0, x, sp)
    y = sp * multiplier
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 1024
        total_tiles = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _softplus_mul_fused[(total_tiles,)](
            x_in, out, n_elements, self.multiplier, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
