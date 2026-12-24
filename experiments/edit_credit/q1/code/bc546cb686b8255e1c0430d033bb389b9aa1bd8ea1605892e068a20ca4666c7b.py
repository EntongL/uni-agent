import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(x_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    y = tl.load(y_ptr + offs, mask=mask)
    combined = x + y
    res = tl.sigmoid(combined)
    out_ptr = out_ptr + row * N + offs
    tl.store(out_ptr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _meshgrid_sigmoid_kernel[(M,)](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
