import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# Elementwise op mirroring reference Model:
#   b = torch.isneginf(x)          # bool: True iff x == -inf
#   out = sigmoid(b)               # float32: sigmoid(1.0) where True else sigmoid(0.0)
#
# torch.sigmoid on the bool tensor upcasts to float32:
#   sigmoid(True) = sigmoid(1.0) ~= 0.7310585975646973
#   sigmoid(False) = sigmoid(0.0) = 0.5
_SIG1 = float(1.0 / (1.0 + math.exp(-1.0)))  # sigmoid(1.0)
_SIG0 = 0.5                                   # sigmoid(0.0) exactly in fp32


@triton.jit
def _neg_inf_sigmoid_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEG_INF_SIG: tl.constexpr,
    ZERO_SIG: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < n_elements
    x = tl.load(x_ptr + block_offsets, mask=block_mask, other=0.0)
    neg_inf = x == float("-inf")
    val = tl.where(neg_inf, NEG_INF_SIG, ZERO_SIG).to(tl.float32)
    tl.store(out_ptr + block_offsets, val, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_inf_sigmoid_kernel[grid](
            x, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            NEG_INF_SIG=_SIG1,
            ZERO_SIG=_SIG0,
        )
        return out
