import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_count_nonzero_dim1_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x = tl.load(x_ptr + row * N + offs_n, mask=mask_n, other=0.0)
    t = tl.math.tanh(x)
    cnt = tl.sum(tl.where(t != 0, 1, 0).to(tl.int32))
    tl.store(out_ptr + row, cnt)


@triton.jit
def _tanh_count_nonzero_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    x = tl.load(x_ptr + offs_m * N + col, mask=mask_m, other=0.0)
    t = tl.math.tanh(x)
    cnt = tl.sum(tl.where(t != 0, 1, 0).to(tl.int32))
    tl.store(out_ptr + col, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 2:
            M, N = shape
        else:
            M = shape[0]
            N = x.numel() // M
        if self.input_size == 1:
            out = torch.empty((M,), dtype=torch.int32, device=x.device)
            _tanh_count_nonzero_dim1_kernel[(M,)](x, out, N, BLOCK_N=triton.next_power_of_2(N))
        else:
            out = torch.empty((N,), dtype=torch.int32, device=x.device)
            _tanh_count_nonzero_dim0_kernel[(N,)](x, out, M, N, BLOCK_M=triton.next_power_of_2(M))
        return out
