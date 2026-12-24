import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(x_ptr, out_ptr, R, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    acc = tl.zeros([BLOCK_SIZE], dtype=x_ptr.dtype.element_ty)
    for start in range(0, R):
        ptr = x_ptr + (row * R + start) * N + offs
        val = tl.load(ptr, mask=mask, other=0.0)
        val = tl.where(tl.isnan(val), 0.0, val)
        acc += val
    tl.store(out_ptr + row, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x = x.contiguous()
        new_shape = self.new_shape
        if len(new_shape) != 2:
            return torch.nansum(torch.reshape(x, new_shape), dim=1)

        dim0, dim1 = new_shape
        R = dim0 if dim0 is not None else (x.numel() // dim1)
        N = dim1 if dim1 is not None else (x.numel() // R)

        out = torch.empty(R, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        _nansum_row_kernel[(R,)](x, out, R, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
