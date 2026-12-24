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
    xb = tl.load(X + block_offsets, mask=mask).to(tl.float32)

    # PReLU scalar weight a
    xb = tl.where(xb >= 0.0, xb, PRELU_A * xb)

    # Softplus beta=1, threshold=20.  z = beta*x.
    # For the log branch we only evaluate where z <= thresh (beta*x<=20), so
    # exp(z) <= exp(20) stays well within fp32 range.  Use the numerically
    # stable identity log1p(exp(z)) = |z|/2 + log(cosh(z)) == z + log1p(exp(-|z|))
    # which never overflows and mirrors torch's log1p path closely.
    z = SP_BETA * xb
    large = xb > SP_THRESH
    ax = tl.abs(z)
    # stable: log(exp(z)+1) = z_pos + log(exp(-ax)+1), z_pos = max(z,0)
    z_pos = tl.maximum(z, 0.0)
    log1pexp = (z_pos + tl.log(tl.exp(-ax) + 1.0)) / SP_BETA
    sp_val = tl.where(large, xb / SP_BETA, log1pexp)

    sp_out = sp_val.to(Y.element_ty)
    tl.store(Y + block_offsets, sp_out, mask=mask)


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
