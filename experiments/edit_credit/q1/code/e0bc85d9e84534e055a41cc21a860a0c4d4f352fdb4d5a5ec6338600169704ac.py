import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(X, Y,
                          M, N, K,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N * K)

    # linear index -> (m, n, k)
    m = offs // (N * K)
    rem = offs % (N * K)
    n = rem // K
    k = rem % K

    x = tl.load(X + offs, mask=mask)
    # Softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))

    # flip along dim 1 (N): n' = N - 1 - n
    n_flip = (N - 1) - n
    y_off = m * (N * K) + n_flip * K + k
    tl.store(Y + y_off, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        N = shape[1]
        K = x.numel() // (M * N)
        total = M * N * K
        y = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _softplus_flip_kernel[grid](x, y, M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return y
