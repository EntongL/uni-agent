import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_where_kernel(X, Out, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    ptr = offset
    while ptr < N_ELEMENTS:
        vals = tl.load(X + ptr)
        result = tl.where(tl.sigmoid(vals) > 0.5, 1.0, -1.0)
        tl.store(Out + ptr, result)
        ptr += BLOCK_SIZE


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_where_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
