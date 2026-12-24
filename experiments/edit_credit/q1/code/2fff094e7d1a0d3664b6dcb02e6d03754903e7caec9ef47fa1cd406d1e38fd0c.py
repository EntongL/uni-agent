import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_tril_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float("-inf"))

    row_max = tl.max(x, axis=1)
    x = x - row_max[:, None]
    exp = tl.exp(x)
    denom = tl.sum(exp, axis=1)
    sm = exp / denom[:, None]

    # lower triangular mask: 1 where col <= row
    tril = (offs_n[None, :] <= offs_m[:, None]).to(sm.dtype)
    out = sm * tril

    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softmax_tril_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
