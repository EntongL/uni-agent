import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(X, Y,
                          M, N, K, L,
                          BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr,
                          BLOCK_K: tl.constexpr,
                          BLOCK_L: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    pid_l = tl.program_id(3)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    # source index along dim1 is flipped: src_n = N - 1 - dst_n
    src_n = (N - 1) - offs_n

    # strides: M*N*K*L ; dim0 stride N*K*L, dim1 stride K*L, dim2 stride L, dim3 stride 1
    x_ptrs = X + offs_m[:, None, None, None] * (N * K * L) \
             + src_n[None, :, None, None] * (K * L) \
             + offs_k[None, None, :, None] * L \
             + offs_l[None, None, None, :]

    mask = (offs_m[:, None, None, None] < M) \
           & (offs_n[None, :, None, None] < N) \
           & (offs_k[None, None, :, None] < K) \
           & (offs_l[None, None, None, :] < L)

    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # Softplus: log(1 + exp(x)), numerically stable
    sp = tl.log1p(tl.exp(x))

    y_ptrs = Y + offs_m[:, None, None, None] * (N * K * L) \
             + offs_n[None, :, None, None] * (K * L) \
             + offs_k[None, None, :, None] * L \
             + offs_l[None, None, None, :]

    tl.store(y_ptrs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N, K, L = x.shape
        y = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        BLOCK_L = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N),
                triton.cdiv(K, BLOCK_K), triton.cdiv(L, BLOCK_L))
        _softplus_flip_kernel[grid](x, y, M, N, K, L,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                    BLOCK_K=BLOCK_K, BLOCK_L=BLOCK_L)
        return y
