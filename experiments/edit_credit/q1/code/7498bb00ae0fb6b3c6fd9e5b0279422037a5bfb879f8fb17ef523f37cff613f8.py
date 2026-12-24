import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(X, W, B, Y,
                            M, N, K,
                            BM: tl.constexpr, BK: tl.constexpr,
                            NITERS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BK + tl.arange(0, BK)

    acc = tl.zeros((BM, BK), dtype=X.dtype.element_ty)

    for i in range(NITERS):
        kk = i * 64 + tl.arange(0, 64)
        offs = rm[:, None] * K + kk[None, :]
        xv = tl.load(X + offs, mask=(rm[:, None] < M), other=0.0)
        xv = tl.maximum(xv, 0.0)
        xv = tl.minimum(xv, 1.0)
        woffs = kk[:, None] * N + rn[None, :]
        wv = tl.load(W + woffs, mask=(rn[None, :] < N), other=0.0)
        acc += tl.dot(xv, wv)

    bv = tl.load(B + rn, mask=(rn < N), other=0.0)
    acc += bv[None, :]

    yoffs = rm[:, None] * N + rn[None, :]
    tl.store(Y + yoffs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        K = self.in_features
        N = self.out_features
        M = x.shape[0]
        BM = 64
        BK = 64
        W = self.linear.weight
        B = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BK))
        _hardtanh_linear_kernel[grid](
            x, W, B, y,
            M, N, K,
            BM=BM, BK=BK, NITERS=K // 64,
        )
        return y
