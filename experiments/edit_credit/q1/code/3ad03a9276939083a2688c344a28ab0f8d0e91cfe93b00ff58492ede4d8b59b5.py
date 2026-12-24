import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(X, Out,
                          M, N, K,
                          BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (M, N, K) contiguous. Reduce over dim=1 (size N) -> Out (M, K).
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    base = X + pid_m * N * K + offs_n[:, None] * K + offs_k[None, :]
    mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)

    acc = tl.full((BLOCK_K,), float("-inf"), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        x = tl.load(base, mask=mask, other=float("-inf"))
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        acc = tl.maximum(acc, tl.max(sp, 0))
        base += BLOCK_N * K

    tl.store(Out + pid_m * K + offs_k, acc, mask=offs_k < K)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        BLOCK_N = 16
        BLOCK_K = 32
        grid = (M, triton.cdiv(K, BLOCK_K))
        _softplus_amax_kernel[grid](x, out, M, N, K,
                                    BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
