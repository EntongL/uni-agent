import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    MODE,  # 0: x@W^T (pytorch); 1: x@W (non-transposed)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]

    if MODE == 0:
        w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]   # [k, n] from W[n,k]
    else:
        w_ptrs = W_ptr + offs_k[:, None] * N + offs_n[None, :]   # [k, n] from W[k,n]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)
        x_ptrs += BLOCK_K
        if MODE == 0:
            w_ptrs += BLOCK_K
        else:
            w_ptrs += BLOCK_K * N

    b = tl.load(B_ptr + offs_n)
    acc += b[None, :]

    out = tl.sum(acc, axis=1) / N
    out_ptrs = OUT_ptr + offs_m
    tl.store(out_ptrs, out, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        W = self.linear.weight
        B = self.linear.bias
        out = torch.empty(M, device=x.device, dtype=torch.float32)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _probe_kernel[grid](
            x, W, B, out,
            M, N, K,
            1,  # probe the non-transposed x@W convention
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
