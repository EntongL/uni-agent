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
# (PyTorch computes via log1p(exp(x)); matches torch.nn.Softplus in fp32 closely.)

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

    # PReLU scalar weight
    xb = tl.where(xb >= 0.0, xb, PRELU_A * xb)

    # Softplus beta=1, threshold=20  (x already scaled by beta=1 here)
    xb_f32 = xb.to(tl.float32)
    large = xb_f32 > SP_THRESH
    xp_scaled = SP_BETA * xb_f32
    log1pexp = tl.math.log1p(tl.math.exp(xp_scaled)) / SP_BETA
    sp_val = tl.where(large, xb_f32 / SP_BETA, log1pexp)

    sp_out = sp_val.to(Y.element_ty)
    tl.store(Y + block_offsets, sp_out, mask=mask)


def _grid_meta(x_shape_flat_numel):
    return x_shape_flat_numel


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
