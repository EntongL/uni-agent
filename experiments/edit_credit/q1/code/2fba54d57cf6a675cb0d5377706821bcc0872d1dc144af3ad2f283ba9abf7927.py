import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(base + offs, mask=mask)
    x = tl.where(tl.isnan(x), 0.0, x)
    tl.store(out_ptr + row, tl.sum(x, axis=0))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x2 = torch.reshape(x, self.new_shape)
        B, K = x2.shape
        out = torch.empty((B,), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _nansum_kernel[(B,)](x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
