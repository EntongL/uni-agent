import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    y = tl.sigmoid(m)
    tl.store(out_ptr + row, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _max_sigmoid_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
