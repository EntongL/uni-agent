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
    acc = tl.full((BLOCK_K,), float("-inf"), dtype=tl.float32)

    for n0 in range(0, N, BLOCK_N):
        offs_n_cur = n0 + offs_n
        mask = (offs_n_cur[:, None] < N) & (offs_k[None, :] < K)
        ptrs = base + offs_n_cur[:, None] * K + offs_k[None, :]
        x = tl.load(ptrs, mask=mask, other=float("-inf")).to(tl.float32)
        # softplus(x) = log(1 + exp(x)), numerically stable
        sp = tl.log1p(tl.exp(x))
        sp = tl.where(mask, sp, float("-inf"))
        acc = tl.maximum(acc, tl.max(sp, axis=0))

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
        grid = (M, triton.cdiv(K, BLOCK_K))
        _softplus_amax_kernel[grid](x, out, M, N, K,
                                    BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
