import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(X, Out,
                          M, N, K,
                          BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    base = X + pid_m * N * K + offs_n[:, None] * K + offs_k[None, :]
    mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)

    acc = tl.full((BLOCK_N,), float("-inf"), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(base, mask=mask, other=float("-inf"))
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        acc = tl.maximum(acc, tl.max(sp, 1))
        base += BLOCK_K

    tl.store(Out + pid_m * N + offs_n, acc, mask=offs_n < N)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_N = 32
        BLOCK_K = 32
        grid = (M, triton.cdiv(N, BLOCK_N))
        _softplus_amax_kernel[grid](x, out, M, N, K,
                                    BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
