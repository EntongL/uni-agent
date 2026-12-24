import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(X, OUT,
                          M, N, K,
                          BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    base = X + pid_m * N * K
    acc = tl.full((BLOCK_K,), float("-inf"), tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n0 = n0 + offs_n
        mask = (offs_n0[:, None] < N) & (offs_k[None, :] < K)
        ptrs = base + offs_n0[:, None] * K + offs_k[None, :]
        x = tl.load(ptrs, mask=mask, other=float("-inf")).to(tl.float32)
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        sp = tl.where(mask, sp, float("-inf"))
        acc = tl.maximum(acc, tl.max(sp, 0))

    out_ptrs = OUT + pid_m * K + offs_k
    tl.store(out_ptrs, acc, mask=offs_k < K)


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
        if K > BLOCK_K:
            BLOCK_K = triton.next_power_of_2(K)
        if N > BLOCK_N:
            BLOCK_N = triton.next_power_of_2(N)

        grid = (M, triton.cdiv(K, BLOCK_K))
        _softplus_amax_kernel[grid](x, out, M, N, K,
                                    BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
