import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rep_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # src row index for output row r is r // 2
    src_m = offs_m // 2

    xmask = (src_m < M) & (offs_n < N)
    vals = tl.load(x_ptr + src_m[:, None] * N + offs_n[None, :], mask=xmask, other=0.0)
    vals = tl.maximum(vals, 0.0)

    outmask = (offs_m < (2 * M)) & (offs_n < N)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], vals, mask=outmask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(2 * M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_rep_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
