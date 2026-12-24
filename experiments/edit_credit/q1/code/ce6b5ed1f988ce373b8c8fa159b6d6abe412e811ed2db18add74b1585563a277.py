import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_count_nonzero_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x = tl.load(x_ptr + row * N + offs_n, mask=mask_n, other=0.0)
    t = tl.math.tanh(x)
    cnt = tl.sum(tl.where(t != 0, 1, 0).to(tl.int32))
    tl.store(out_ptr + row, cnt)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int32, device=x.device)
        _tanh_count_nonzero_kernel[(M,)](x, out, N, BLOCK_N=triton.next_power_of_2(N))
        return out
