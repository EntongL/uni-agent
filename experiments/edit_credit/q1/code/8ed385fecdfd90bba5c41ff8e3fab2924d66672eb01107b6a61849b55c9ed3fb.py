import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gemm_kernel(
    X,          # [M, K] input activations
    W,          # [N, K] Linear weight
    B,          # [N]  Linear bias
    OUT,        # [M, N] output
    M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # --- softmax over dim=1 for the rows in this block (full row of K) ---
    m_mask = offs_m < M
    # per-row max for numerical stability
    row_max = tl.full((BM,), float("-inf"), tl.float32)
    k_mask = tl.arange(0, BK) < K
    for k0 in tl.range(0, K, BK):
        a = tl.load(X + offs_m[:, None] * K + (k0 + tl.arange(0, BK))[None, :],
                    mask=m_mask[:, None] & ((k0 + tl.arange(0, BK))[None, :] < K),
                    other=float("-inf")).to(tl.float32)
        row_max = tl.maximum(row_max, tl.max(a, axis=1))

    # sum of exp(x - max)
    row_sum = tl.zeros((BM,), tl.float32)
    for k0 in tl.range(0, K, BK):
        a = tl.load(X + offs_m[:, None] * K + (k0 + tl.arange(0, BK))[None, :],
                    mask=m_mask[:, None] & ((k0 + tl.arange(0, BK))[None, :] < K),
                    other=float("-inf")).to(tl.float32)
        e = tl.exp(a - row_max[:, None])
        e = tl.where(m_mask[:, None] & ((k0 + tl.arange(0, BK))[None, :] < K), e, 0.0)
        row_sum += tl.sum(e, axis=1)

    # --- GEMM: acc[m, n] = sum_k (e[m,k]/row_sum[m]) * W[n,k] ---
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in tl.range(0, K, BK):
        kidx = k0 + tl.arange(0, BK)
        valid_k = kidx < K
        a = tl.load(X + offs_m[:, None] * K + kidx[None, :],
                    mask=m_mask[:, None] & valid_k[None, :],
                    other=float("-inf")).to(tl.float32)
        e = tl.exp(a - row_max[:, None])
        e = tl.where(m_mask[:, None] & valid_k[None, :], e, 0.0)
        e = e / row_sum[:, None]  # clamp(min=0.0) is a no-op for softmax output
        w = tl.load(W + offs_n[None, :] * K + kidx[:, None],
                    mask=valid_k[:, None] & (offs_n[None, :] < N),
                    other=0.0).to(tl.float32)
        acc = tl.dot(e, w, acc)

    # bias
    b = tl.load(B + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc += b[None, :]

    out_mask = m_mask[:, None] & (offs_n[None, :] < N)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)
        self.in_features = 1024
        self.out_features = num_classes

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.fc.weight
        bias = self.fc.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softmax_gemm_kernel[grid](
            x, W, bias, out,
            M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
