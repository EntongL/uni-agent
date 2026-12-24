import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(X, Y, Out,
                     B, M, K, N,
                     clip_value,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = X + pid_b * M * K
    y_base = Y + pid_b * K * N
    out_base = Out + pid_b * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + offs_k
        x_ptrs = x_base + offs_m[:, None] * K + k_offs[None, :]
        y_ptrs = y_base + k_offs[:, None] * N + offs_n[None, :]
        x_mask = (offs_m[:, None] < M) & (k_offs[None, :] < K)
        y_mask = (k_offs[:, None] < K) & (offs_n[None, :] < N)
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)
        y = tl.load(y_ptrs, mask=y_mask, other=0.0)
        x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
        acc += tl.dot(x, y)

    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 16)
        BN = min(triton.next_power_of_2(N), 16)
        BK = min(triton.next_power_of_2(K), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _clip_bmm_kernel[grid](x, y, out, B, M, K, N, self.clip_value,
                               BM=BM, BN=BN, BK=BK)
        return out
