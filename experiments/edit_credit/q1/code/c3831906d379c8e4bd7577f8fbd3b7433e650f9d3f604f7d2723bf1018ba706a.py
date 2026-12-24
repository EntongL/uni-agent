import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X_ptr, OUT_ptr,
                         M, N,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float('-inf'))

    x_max = tl.max(x, 1)
    x_shifted = x - x_max[:, None]
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, 1)
    result = x_exp / x_sum[:, None]

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        M, N = x.shape
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = min(triton.next_power_of_2(M), 64)

        grid = (triton.cdiv(M, BLOCK_M),)
        _softmax_dim1_kernel[grid](
            x_contig, out,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
