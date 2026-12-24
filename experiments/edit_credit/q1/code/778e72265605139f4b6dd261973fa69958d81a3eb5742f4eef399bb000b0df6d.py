import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x)
    y = (y - 1.0) / (y + 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _select_kernel(arr_ptr, N, out_ptr, BLOCK_SIZE: tl.constexpr):
    # arr is pre-sorted ascending; N is even -> median = mean of arr[N/2-1] and arr[N/2]
    k = N // 2
    a = tl.load(arr_ptr + (k - 1))
    b = tl.load(arr_ptr + k)
    tl.store(out_ptr, (a + b) * 0.5)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        y = torch.empty_like(x)
        _tanh_kernel[(triton.cdiv(N, 1024),)](x, y, N, BLOCK_SIZE=1024)
        arr = y.view(-1).sort().values
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _select_kernel[(1,)](arr, N, out, BLOCK_SIZE=1)
        return out
