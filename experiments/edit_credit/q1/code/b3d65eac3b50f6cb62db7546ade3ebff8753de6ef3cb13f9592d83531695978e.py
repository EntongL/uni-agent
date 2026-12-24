import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_logical_or_sub_kernel(
    X1, W1, X2, W2, Out1, Out2,
    N1, N2,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    offs_m1 = tl.arange(0, BM)
    offs_m2 = tl.arange(0, BM)
    # ---- part 1: logical_or(x1, w1) @ w1^T  -> Out1 [M1, N1] ----
    for pid_n in range(0, N1 // BN):
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, N1, BK):
            offs_k = k + tl.arange(0, BK)
            x = tl.load(X1 + offs_m1[:, None] * N1 + offs_k[None, :],
                        mask=(offs_m1 < 1)[:, None], other=0.0)
            w = tl.load(W1 + offs_n[:, None] * N1 + offs_k[None, :],
                        mask=(offs_k < N1)[None, :], other=0.0)
            xo = x.to(tl.uint32, bitcast=True)
            wo = w.to(tl.uint32, bitcast=True)
            res = tl.where((xo | wo) != 0, 1.0, 0.0)
            acc += tl.dot(res, tl.trans(w))
        tl.store(Out1 + offs_m1[:, None] * N1 + offs_n[None, :], acc,
                 mask=(offs_m1 < 1)[:, None])
    # ---- part 2: x2 @ w2^T - w2 @ w2^T  -> Out2 [M2, N2] ----
    for pid_n in range(0, N2 // BN):
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, N2, BK):
            offs_k = k + tl.arange(0, BK)
            x = tl.load(X2 + offs_m2[:, None] * N2 + offs_k[None, :],
                        mask=(offs_m2 < 1)[:, None], other=0.0)
            w = tl.load(W2 + offs_n[:, None] * N2 + offs_k[None, :],
                        mask=(offs_k < N2)[None, :], other=0.0)
            acc -= tl.dot(x, tl.trans(w))
        tl.store(Out2 + offs_m2[:, None] * N2 + offs_n[None, :], acc,
                 mask=(offs_m2 < 1)[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.in_features_1 = in_features_1
        self.in_features_2 = in_features_2
        self.out_features = out_features
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        n1 = self.in_features_1
        n2 = self.in_features_2
        o = self.out_features
        x1f = x1.reshape(-1)
        x2f = x2.reshape(-1)
        out1 = torch.empty(x1f.numel(), o, device=x1.device, dtype=torch.float32)
        out2 = torch.empty(x2f.numel(), o, device=x2.device, dtype=torch.float32)
        _fused_logical_or_sub_kernel[(1,)](
            x1f, self.weight_1, x2f, self.weight_2, out1, out2,
            n1, n2, BM=16, BN=16, BK=32,
        )
        return out1, out2
