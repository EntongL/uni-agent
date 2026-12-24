import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, M, Var, C, H, W, eps, NUM_PROGS, BLOCK_SIZE: tl.constexpr):
    total = H * W
    for c in range(0, C, NUM_PROGS):
        offs = tl.arange(0, BLOCK_SIZE)
        s1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        base = c * H * W
        for i in range(0, total, BLOCK_SIZE):
            idx = i + offs
            v = tl.load(X + base + idx).to(tl.float32)
            s1 += v
            s2 += v * v
        mean = tl.sum(s1) / total
        var = tl.sum(s2) / total - mean * mean
        tl.store(M + c, mean)
        tl.store(Var + c, var + eps)


@triton.jit
def _bn_apply_kernel(X, Y, M, Var, Gamma, Beta, C, H, W, NUM_PROGS, BLOCK_SIZE: tl.constexpr):
    total = H * W
    for c in range(0, C, NUM_PROGS):
        offs = tl.arange(0, BLOCK_SIZE)
        mean = tl.load(M + c)
        rstd = tl.rsqrt(tl.load(Var + c))
        gamma = tl.load(Gamma + c)
        beta = tl.load(Beta + c)
        base = c * H * W
        for i in range(0, total, BLOCK_SIZE):
            idx = i + offs
            v = tl.load(X + base + idx).to(tl.float32)
            y = (v - mean) * rstd * gamma + beta
            tl.store(Y + base + idx, y.to(Y.dtype.element_ty))


@triton.jit
def _gn_stats_kernel(Y, M, Var, C, H, W, num_groups, cpg, eps, NUM_PROGS, BLOCK_SIZE: tl.constexpr):
    total = cpg * H * W
    for g in range(0, num_groups, NUM_PROGS):
        offs = tl.arange(0, BLOCK_SIZE)
        s1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        base = g * cpg * H * W
        for i in range(0, total, BLOCK_SIZE):
            idx = i + offs
            v = tl.load(Y + base + idx).to(tl.float32)
            s1 += v
            s2 += v * v
        mean = tl.sum(s1) / total
        var = tl.sum(s2) / total - mean * mean
        tl.store(M + g, mean)
        tl.store(Var + g, var + eps)


@triton.jit
def _gn_apply_kernel(Y, OUT, M, Var, C, H, W, num_groups, cpg, NUM_PROGS, BLOCK_SIZE: tl.constexpr):
    total = cpg * H * W
    for g in range(0, num_groups, NUM_PROGS):
        offs = tl.arange(0, BLOCK_SIZE)
        mean = tl.load(M + g)
        rstd = tl.rsqrt(tl.load(Var + g))
        base = g * cpg * H * W
        for i in range(0, total, BLOCK_SIZE):
            idx = i + offs
            v = tl.load(Y + base + idx).to(tl.float32)
            o = (v - mean) * rstd
            tl.store(OUT + base + idx, o.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.cpg = num_features // num_groups
        self.eps = 1e-5
        self.bn = nn.BatchNorm2d(num_features)

    def forward(self, x):
        N, C, H, W = x.shape
        cpg = self.cpg
        num_groups = self.num_groups
        eps = self.eps
        dev = x.device

        bn_mean = torch.empty(C, dtype=torch.float32, device=dev)
        bn_var = torch.empty(C, dtype=torch.float32, device=dev)
        y = torch.empty_like(x)
        out = torch.empty_like(x)

        _bn_stats_kernel[(256,)](x, bn_mean, bn_var, C, H, W, eps, 256, BLOCK_SIZE=256)
        _bn_apply_kernel[(256,)](x, y, bn_mean, bn_var, self.bn.weight, self.bn.bias,
                                 C, H, W, 256, BLOCK_SIZE=256)

        gn_mean = torch.empty(num_groups, dtype=torch.float32, device=dev)
        gn_var = torch.empty(num_groups, dtype=torch.float32, device=dev)
        _gn_stats_kernel[(256,)](y, gn_mean, gn_var, C, H, W, num_groups, cpg, eps,
                                 256, BLOCK_SIZE=256)
        _gn_apply_kernel[(256,)](y, out, gn_mean, gn_var, C, H, W, num_groups, cpg,
                                 256, BLOCK_SIZE=256)
        return out
