import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = tanh( sum_k x[m, k] * w[n, k] + b[n] )
    # Elementwise outer-product reduction (no tl.dot) for cross-backend robustness.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    b = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in tl.range(0, tl.cdiv(K, BK)):
        kmask = (offs_k + kb * BK) < K
        xk = tl.load(x_ptrs, mask=m_mask[:, None] & kmask[None, :], other=0.0)
        wk = tl.load(w_ptrs, mask=n_mask[:, None] & kmask[None, :], other=0.0)
        acc += tl.sum(xk[:, :, None] * wk[None, :, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    acc = acc + b[None, :]
    # tanh(x) = 1 - 2 / (exp(2x) + 1), stable for x < 0; symmetric form for x >= 0
    t = tl.exp(2.0 * acc)
    y = tl.where(acc >= 0.0, 1.0 - 2.0 / (t + 1.0), 2.0 / (1.0 / t + 1.0) - 1.0)
    y = y.to(out_ptr.dtype.element_ty)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sort_kernel(src_ptr, dst_ptr, total, K: tl.constexpr):
    # Single one-shot ascending sort of `total` (= K) values via multi-program
    # repeated argmin selection. No host-side loop; one launch for the whole sort.
    pos = tl.program_id(0)
    offs = tl.arange(0, K)
    vals = tl.load(src_ptr + offs)
    for _ in tl.range(0, K):
        m = tl.min(vals, axis=0)
        i = tl.argmin(vals, axis=0)
        tl.store(dst_ptr + _, m)
        vals = tl.where(offs == i, float('inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x2d = x.reshape(-1, self.in_features)
        M, K = x2d.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias

        # Contiguous [N, K] weight for stable pointer indexing.
        w2d = w.reshape(N, K).contiguous()

        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
        BM = 128
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x2d, w2d, b, out, M, N, K, BM=BM, BN=BN, BK=BK)

        total = M * N  # 16384, divides the 1.5 Mbit UB
        src = out.reshape(-1)
        dst = torch.empty((total,), dtype=out.dtype, device=x2d.device)
        _sort_kernel[(total,)](src, dst, total, K=total)
        return dst
