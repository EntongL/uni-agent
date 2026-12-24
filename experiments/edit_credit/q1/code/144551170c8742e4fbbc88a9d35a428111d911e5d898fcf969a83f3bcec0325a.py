import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(x_ptr, out_ptr,
                           M, N,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0)
    is_nan = (x != x)
    is_inf = (x > 0) & ((x * 0) != 0)
    valid = mask & ~(is_nan | is_inf)
    xz = tl.where(valid, x, 0.0)

    acc = tl.sum(xz, axis=0)
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _reshape_nansum_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
