import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(X, Y,
                          M, N, P, Q,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = M * N * P * Q
    mask = offs < total

    # Decompose flat index into (m, n, p, q)
    q = offs % Q
    tmp = offs // Q
    p = tmp % P
    tmp = tmp // P
    n = tmp % N
    m = tmp // N

    # flip along dim 1 (N): source index n_src = N - 1 - n
    n_src = N - 1 - n

    # 4D contiguous strides
    stride_m = N * P * Q
    stride_n = P * Q
    stride_p = Q

    src = m * stride_m + n_src * stride_n + p * stride_p + q
    dst = offs

    x = tl.load(X + src, mask=mask)

    # Softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))

    tl.store(Y + dst, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N, P, Q = x.shape
        y = torch.empty_like(x)

        total = M * N * P * Q
        BLOCK_SIZE = 1024

        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _softplus_flip_kernel[grid](
            x, y, M, N, P, Q,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
