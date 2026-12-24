import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(X, W, B, Y, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(W + offs_n[None, :] * K + offs_k[:, None])
        acc += tl.dot(a, b)
    bias = tl.load(B + offs_n)
    y = tl.math.tanh(acc + bias[None, :])
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], y,
             mask=mask_m[:, None])


@triton.jit
def _scatter_rank_kernel(Y, OUT, N, BLK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (N // BLK)
    j0 = (pid % (N // BLK)) * BLK
    joffs = j0 + tl.arange(0, BLK)
    vals = tl.load(Y + row * N + joffs)
    less = tl.zeros((BLK,), dtype=tl.int32)
    for c0 in range(0, N, BLK):
        c = c0 + tl.arange(0, BLK)
        cm = c < N
        cvals = tl.load(Y + row * N + c, mask=cm, other=float('inf'))
        lt = tl.where((cvals[None, :] < vals[:, None]) & cm[None, :], 1, 0)
        less += tl.sum(lt, axis=1)
    eq = tl.zeros((BLK, BLK), dtype=tl.int32)
    for c0 in range(0, N, BLK):
        c = c0 + tl.arange(0, BLK)
        cm = c < N
        cvals = tl.load(Y + row * N + c, mask=cm, other=float('inf'))
        e = tl.where((cvals[None, :] == vals[:, None]) &
                     (c[None, :] <= joffs[:, None]) & cm[None, :], 1, 0)
        eq += e
    tieoff = tl.max(tl.cumsum(eq, axis=1), axis=1)
    rank = less + tieoff
    tl.store(OUT + row * N + rank, vals)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        x = x.contiguous()
        m = x.shape[0]
        n = self.out_features
        k = self.in_features
        y = torch.empty((m, n), device=x.device, dtype=torch.float32)
        BM, BN, BK = 32, 64, 64
        grid = ((m // BM) * (n // BN),)
        _linear_tanh_kernel[grid](x, w, b, y, m, n, k,
                                  BM=BM, BN=BN, BK=BK, num_warps=4)
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        BLK = 64
        grid2 = (m * (n // BLK),)
        _scatter_rank_kernel[grid2](y, out, n, BLK=BLK, num_warps=4)
        return out
