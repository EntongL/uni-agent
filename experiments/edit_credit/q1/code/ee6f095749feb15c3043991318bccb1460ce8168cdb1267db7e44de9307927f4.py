import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # silu(x) = x * sigmoid(x)
    sig_x = tl.sigmoid(x)
    silu_x = x * sig_x
    # out = sigmoid(silu(x))
    out = tl.sigmoid(silu_x)
    tl.store(Y + offsets, out, mask=mask)


def _next_pow2(n):
    n = int(n)
    if n <= 0:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_sigmoid_kernel[grid](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
