import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_tanh_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # tanh(x)
    e2x = tl.exp(2.0 * x)
    tanh_x = (e2x - 1.0) / (e2x + 1.0)
    # silu(tanh_x) = tanh_x * sigmoid(tanh_x)
    sig = tl.sigmoid(tanh_x)
    out = tanh_x * sig
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
