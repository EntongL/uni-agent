import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm = offs_m < M
    rn = offs_n < N
    mask = rm[:, None] & rn[None, :]

    # output row 2*m and 2*m+1 both equal relu(x[m, :])
    in_row = offs_m // 2
    x_ptrs = X + in_row[:, None] * N + offs_n[None, :]
    xv = tl.load(x_ptrs, mask=mask, other=0.0)
    rv = tl.maximum(xv, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, rv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * 2, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M * 2, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
