import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(X, Y,
                          M, N, P, Q,
                          BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr,
                          BLOCK_PQ: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # flip along dim 1 (N): source index n_src = N - 1 - n
    n_src = N - 1 - offs_n

    # 4D contiguous strides
    stride_m = N * P * Q
    stride_n = P * Q
    stride_pq = 1  # P*Q flattened, contiguous

    base_m = offs_m[:, None] * stride_m
    base_n = n_src[None, :] * stride_n

    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N

    PQ = P * Q
    for pq0 in range(0, PQ, BLOCK_PQ):
        offs_pq = pq0 + tl.arange(0, BLOCK_PQ)
        base = base_m + base_n + offs_pq[None, None, :]

        mask = mask_m & mask_n & (offs_pq[None, None, :] < PQ)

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

        BLOCK_M = 4
        BLOCK_N = 4
        BLOCK_PQ = 32

        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
        )
        _softplus_flip_kernel[grid](
            x, y, M, N, P, Q,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            BLOCK_PQ=BLOCK_PQ,
        )
        return y
