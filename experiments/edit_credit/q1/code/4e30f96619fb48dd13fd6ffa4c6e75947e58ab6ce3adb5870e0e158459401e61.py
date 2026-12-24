import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(X, Y, Out,
                     M, N, K,
                     clip_value,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = X + batch * M * K
    y_base = Y + batch * K * N
    out_base = Out + batch * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        a = tl.minimum(tl.maximum(a, -clip_value), clip_value)

        c_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]
        c_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        c = tl.load(c_ptrs, mask=c_mask, other=0.0)

        acc = tl.dot(a, c, acc)

    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _clip_bmm_kernel[grid](x, y, out, M, N, K, self.clip_value,
                               BM=BM, BN=BN, BK=BK)
        return out
