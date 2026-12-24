import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, K, M, D,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    offs = rm[:, None] * M + rn[None, :]
    mask = (rm[:, None] < K) & (rn[None, :] < M)
    triu_mask = (rn[None, :] - rm[:, None]) >= D

    val = tl.load(X + offs, mask=mask & triu_mask, other=0.0)

    # truncating modulo (fmod), then adjust to PyTorch remainder semantics
    # for the nonnegative divisor 3.0.
    a = val
    b = 3.0
    q = tl.math.trunc(a / b)
    r = a - q * b
    r = tl.where(r < 0, r + b, r)

    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        K, M = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(K, BLOCK_M), triton.cdiv(M, BLOCK_N))
        _triu_remainder_kernel[grid](
            x, out, K, M, self.diagonal,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
