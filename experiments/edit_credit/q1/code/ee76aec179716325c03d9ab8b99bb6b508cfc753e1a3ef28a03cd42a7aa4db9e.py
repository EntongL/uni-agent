import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k % K, BLOCK_K), BLOCK_K)
        # x: (BLOCK_M, BLOCK_K)
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :])
        # w: (N, K) -> load as (BLOCK_K, BLOCK_N)
        w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(x, w)

    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]

    # argmax over dim=1 (N), store as int64 index
    idx = tl.argmax(acc, axis=1)
    tl.store(out_ptr + offs_m, idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Mirror the reference structure: a single nn.Linear named "linear".
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features

        w = self.linear.weight
        b = self.linear.bias
        if w.device != x.device:
            w = w.to(x.device)
            b = b.to(x.device)

        out = torch.empty(M, dtype=torch.int64, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32

        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _linear_argmax_kernel[grid](
            x,
            w,
            b,
            out,
            M,
            N,
            K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
