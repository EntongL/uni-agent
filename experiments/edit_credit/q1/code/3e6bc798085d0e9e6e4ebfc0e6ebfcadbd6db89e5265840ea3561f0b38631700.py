import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(X, Y,
                          M, N, K, L,
                          BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr,
                          BLOCK_T: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_t = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)

    # source index along dim1 is flipped: src_n = N - 1 - dst_n
    src_n = (N - 1) - offs_n

    # flattened trailing dim T = K*L, contiguous.
    # dim0 stride N*T, dim1 stride T, trailing stride 1
    x_ptrs = X + offs_m[:, None, None] * (N * K * L) \
             + src_n[None, :, None] * (K * L) \
             + offs_t[None, None, :]

    mask = (offs_m[:, None, None] < M) \
           & (offs_n[None, :, None] < N) \
           & (offs_t[None, None, :] < (K * L))

    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # Softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))

    y_ptrs = Y + offs_m[:, None, None] * (N * K * L) \
             + offs_n[None, :, None] * (K * L) \
             + offs_t[None, None, :]

    tl.store(y_ptrs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N, K, L = x.shape
        T = K * L
        y = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_T = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), triton.cdiv(T, BLOCK_T))
        _softplus_flip_kernel[grid](x, y, M, N, K, L,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_T=BLOCK_T)
        return y
