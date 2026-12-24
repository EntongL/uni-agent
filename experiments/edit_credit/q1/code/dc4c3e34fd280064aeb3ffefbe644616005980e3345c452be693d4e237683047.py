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
def _prelu_softplus_kernel(X, Y, n_elements,
                           PRELU_A, SP_BETA, SP_THRESH,
                           BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < n_elements
    xb = tl.load(X + block_offsets, mask=mask)
    xf = xb.to(tl.float32)

    # PReLU scalar weight a
    xf = tl.where(xf >= 0.0, xf, PRELU_A * xf)

    # Softplus beta=1, threshold=20.  z = beta*x.
    # Stable log1p(exp(z)) == max(z,0) + log(exp(-|z|)+1); never overflows.
    z = SP_BETA * xf
    large = xf > SP_THRESH
    ax = tl.abs(z)
    z_pos = tl.maximum(z, 0.0)
    log1pexp = (z_pos + tl.log(tl.exp(-ax) + 1.0)) / SP_BETA
    sp_val = tl.where(large, xf / SP_BETA, log1pexp)

    tl.store(Y + block_offsets, sp_val.to(xb.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        n = x.numel()

        BLOCK_SIZE = 1024
        num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        _prelu_softplus_kernel[(num_blocks,)](
            x, out, n,
            _PRELU_A, _SP_BETA, _SP_THRESH,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
