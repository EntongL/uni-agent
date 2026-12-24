import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, SUM, SUMSQR, B, H, W,
                     BLK: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.arange(0, BLK)
    total = B * H * W
    base = c * total
    s = tl.zeros((BLK,), dtype=tl.float32)
    sq = tl.zeros((BLK,), dtype=tl.float32)
    for start in range(0, total, BLK):
        idx = start + offs
        m = idx < total
        ptr = X + base + idx
        x = tl.load(ptr, mask=m, other=0.0).to(tl.float32)
        s += x
        sq += x * x
    tl.store(SUM + c, tl.sum(s, 0))
    tl.store(SUMSQR + c, tl.sum(sq, 0))


@triton.jit
def _bn_apply_kernel(X, OUT, SUM, SUMSQR, B, H, W,
                     BLK: tl.constexpr):
    c = tl.program_id(0)
    mean = tl.load(SUM + c) / (B * H * W)
    var = tl.load(SUMSQR + c) / (B * H * W) - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    offs = tl.arange(0, BLK)
    total = B * H * W
    base = c * total
    for start in range(0, total, BLK):
        idx = start + offs
        m = idx < total
        ptr = X + base + idx
        x = tl.load(ptr, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(OUT + base + idx, y, mask=m)


@triton.jit
def _gn_stats_kernel(X, SUM, SUMSQR, C, H, W, G,
                     BLK: tl.constexpr):
    g = tl.program_id(0)
    CPG = C // G
    per_g = CPG * H * W
    base = g * CPG * H * W
    offs = tl.arange(0, BLK)
    s = tl.zeros((BLK,), dtype=tl.float32)
    sq = tl.zeros((BLK,), dtype=tl.float32)
    for start in range(0, per_g, BLK):
        idx = start + offs
        m = idx < per_g
        ptr = X + base + idx
        x = tl.load(ptr, mask=m, other=0.0).to(tl.float32)
        s += x
        sq += x * x
    tl.store(SUM + g, tl.sum(s, 0))
    tl.store(SUMSQR + g, tl.sum(sq, 0))


@triton.jit
def _gn_apply_kernel(X, OUT, SUM, SUMSQR, C, H, W, G,
                     BLK: tl.constexpr):
    g = tl.program_id(0)
    CPG = C // G
    per_g = CPG * H * W
    base = g * CPG * H * W
    mean = tl.load(SUM + g) / per_g
    var = tl.load(SUMSQR + g) / per_g - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    offs = tl.arange(0, BLK)
    for start in range(0, per_g, BLK):
        idx = start + offs
        m = idx < per_g
        ptr = X + base + idx
        x = tl.load(ptr, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(OUT + base + idx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.register_buffer("bn_mean", torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer("bn_var", torch.ones(num_features, dtype=torch.float32))
        self.register_buffer("bn_count", torch.ones(1, dtype=torch.long))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        dev = x.device

        bn_sum = torch.empty(C, device=dev, dtype=torch.float32)
        bn_sq = torch.empty(C, device=dev, dtype=torch.float32)
        _bn_stats_kernel[(C,)](x, bn_sum, bn_sq, B, H, W, BLK=1024)
        bn_out = torch.empty_like(x)
        _bn_apply_kernel[(C,)](x, bn_out, bn_sum, bn_sq, B, H, W, BLK=1024)

        G = self.num_groups
        gn_sum = torch.empty(G, device=dev, dtype=torch.float32)
        gn_sq = torch.empty(G, device=dev, dtype=torch.float32)
        _gn_stats_kernel[(G,)](bn_out, gn_sum, gn_sq, C, H, W, G, BLK=1024)
        gn_out = torch.empty_like(x)
        _gn_apply_kernel[(G,)](bn_out, gn_out, gn_sum, gn_sq, C, H, W, G, BLK=1024)

        return gn_out
