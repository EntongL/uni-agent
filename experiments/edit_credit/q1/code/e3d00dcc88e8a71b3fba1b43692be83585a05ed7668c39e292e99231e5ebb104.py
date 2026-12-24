import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_ge_kernel(X_ptr, ADD_ptr, OUT_ptr,
                   M, N,
                   comparison_value,
                   BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    add = tl.load(ADD_ptr + offs_n, mask=mask_n, other=0.0)

    y = x + add[None, :]
    res = y >= comparison_value

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, addition_value, comparison_value):
        super().__init__()
        self.input_size = input_size
        self.addition_value = nn.Parameter(torch.randn(addition_value))
        self.comparison_value = comparison_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _add_ge_kernel[grid](
            x, self.addition_value, out,
            M, N,
            self.comparison_value,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
