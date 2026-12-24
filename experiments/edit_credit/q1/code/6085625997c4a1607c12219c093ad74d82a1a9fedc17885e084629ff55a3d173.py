import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    Xp, Wp, Bp, Yp,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = Xp + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    # W row-major [N, K]; W[n, k]
    w_ptrs = Wp + offs_n[None, :] * K + tl.arange(0, BK)[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        if EVEN_K:
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
        else:
            k = _k + tl.arange(0, BK)
            am = (offs_m[:, None] < M) & (k[None, :] < K)
            an = (offs_n[None, :] < N) & (k[:, None] < K)
            a = tl.load(x_ptrs, mask=am, other=0.0)
            b = tl.load(w_ptrs, mask=an, other=0.0)
        a = tl.minimum(tl.maximum(a, 0.0), 1.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bvec = tl.load(Bp + offs_n).to(tl.float32)
    acc += bvec[None, :]

    out_dtype = tl.load(Yp + 0).dtype
    y = acc.to(out_dtype)

    y_ptrs = Yp + offs_m[:, None] * N + offs_n[None, :]
    m_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptrs, y, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = min(64, max(16, triton.next_power_of_2(N)))
        BK = min(64, triton.next_power_of_2(K))
        even_k = (K % BK) == 0

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_kernel[grid](
            x, w, b, y, M, N, K,
            BM=BM, BN=BN, BK=BK, EVEN_K=even_k,
        )
        return y
