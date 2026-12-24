import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, Out, M, N,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    in_row = row // 2
    offs_m = in_row
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x = tl.load(X + offs_m * N + offs_n, mask=mask_n, other=0.0)
    y = tl.maximum(x, 0.0)
    out_ptrs = Out + row * N + offs_n
    tl.store(out_ptrs, y, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (2 * M,)
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BLOCK_M=1, BLOCK_N=BLOCK_N)
        return out
