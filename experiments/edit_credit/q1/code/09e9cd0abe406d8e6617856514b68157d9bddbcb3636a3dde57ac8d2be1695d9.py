import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X, W, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    x = tl.load(X + cols)
    w = tl.load(W + rows[:, None] * N + cols[None, :])
    res = tl.where((x[None, :] != 0) | (w != 0), 1, 0)
    tl.store(OUT + rows[:, None] * N + cols[None, :], res)


@triton.jit
def _sub_kernel(X, W, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    x = tl.load(X + cols)
    w = tl.load(W + rows[:, None] * N + cols[None, :])
    tl.store(OUT + rows[:, None] * N + cols[None, :], x[None, :] - w)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))
        self.m1 = out_features
        self.n1 = in_features_1
        self.m2 = out_features
        self.n2 = in_features_2

    def forward(self, x1, x2):
        x1 = x1.reshape(-1)
        x2 = x2.reshape(-1)
        out1 = torch.empty((self.m1, self.n1), device=x1.device, dtype=x1.dtype)
        out2 = torch.empty((self.m2, self.n2), device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(self.m1, self.n1)](
            x1, self.weight_1, out1, self.m1, self.n1, BM=self.m1, BN=self.n1
        )
        _sub_kernel[(self.m2, self.n2)](
            x2, self.weight_2, out2, self.m2, self.n2, BM=self.m2, BN=self.n2
        )
        return out1, out2
