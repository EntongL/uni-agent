import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr,
                                   M, N,
                                   BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    src_row = row // 2
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(x_ptr + src_row * N + offs_n, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(out_ptr + row * N + offs_n, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M * 2, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _relu_repeat_interleave_kernel[(M * 2,)](
            x, out, M, N, BLOCK_N=BLOCK_N
        )
        return out
