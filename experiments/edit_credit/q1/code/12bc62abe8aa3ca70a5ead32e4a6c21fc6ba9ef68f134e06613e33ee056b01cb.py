import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _my_tanh(v):
    e = tl.exp(-2.0 * v)
    return (1.0 - e) / (1.0 + e)


@triton.jit
def _sort_median_kernel(x_ptr, out_ptr, n_elements,
                        BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    v = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    v = _my_tanh(v)
    for _ in range(128):
        shifted = tl.roll(v, -1)
        v = tl.minimum(v, shifted)
    idx0 = (n_elements - 1) // 2
    idx1 = n_elements // 2
    v0 = tl.sum(tl.where(offs == idx0, v, 0.0))
    v1 = tl.sum(tl.where(offs == idx1, v, 0.0))
    res = (v0 + v1) / 2.0
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(n_elements)
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _sort_median_kernel[(1,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
