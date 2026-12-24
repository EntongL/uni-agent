import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(X, Y,
                          M, N, P, Q,
                          BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr,
                          BLOCK_P: tl.constexpr,
                          BLOCK_Q: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_p = tl.program_id(2)
    pid_q = tl.program_id(3)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)

    # flip along dim 1 (N): source index n_src = N - 1 - n
    n_src = N - 1 - offs_n

    # 4D contiguous strides
    stride_m = N * P * Q
    stride_n = P * Q
    stride_p = Q
    stride_q = 1

    base = offs_m[:, None, None, None] * stride_m \
        + n_src[None, :, None, None] * stride_n \
        + offs_p[None, None, :, None] * stride_p \
        + offs_q[None, None, None, :] * stride_q

    mask = (offs_m[:, None, None, None] < M) \
        & (offs_n[None, :, None, None] < N) \
        & (offs_p[None, None, :, None] < P) \
        & (offs_q[None, None, None, :] < Q)

    x = tl.load(X + base, mask=mask)

    # Softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))

    tl.store(Y + base, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N, P, Q = x.shape
        y = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_P = 8
        BLOCK_Q = 8

        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
            triton.cdiv(P, BLOCK_P),
            triton.cdiv(Q, BLOCK_Q),
        )
        _softplus_flip_kernel[grid](
            x, y, M, N, P, Q,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            BLOCK_P=BLOCK_P, BLOCK_Q=BLOCK_Q,
        )
        return y
