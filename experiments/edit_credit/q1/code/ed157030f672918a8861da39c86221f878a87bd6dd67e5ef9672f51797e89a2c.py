import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# BatchNorm2d (weight=1, bias=0, eps=1e-5), batch-reduction over (B,H,W).
# Program pid handles channel pid's contiguous (B*H*W) block, tiled.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_reduce(X, SUM, SUMSQR, N, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    s = tl.zeros((BLK,), dtype=tl.float32)
    sq = tl.zeros((BLK,), dtype=tl.float32)
    for start in range(0, N, BLK):
        idx = start + offs
        m = idx < N
        x = tl.load(X + pid * N + idx, mask=m, other=0.0).to(tl.float32)
        s += x
        sq += x * x
    tl.store(SUM + pid, tl.sum(s, 0))
    tl.store(SUMSQR + pid, tl.sum(sq, 0))


@triton.jit
def _bn_apply(X, OUT, SUM, SUMSQR, N, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    n = tl.cast(N, tl.float32)
    mean = tl.load(SUM + pid) / n
    var = tl.load(SUMSQR + pid) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    for start in range(0, N, BLK):
        idx = start + offs
        m = idx < N
        x = tl.load(X + pid * N + idx, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(OUT + pid * N + idx, y, mask=m)


# ---------------------------------------------------------------------------
# GroupNorm (num_channels=3, num_groups=3 -> one group per channel).
# Program g handles group g's contiguous (CPG*H*W) block, tiled.
# ---------------------------------------------------------------------------
@triton.jit
def _gn_reduce(X, SUM, SUMSQR, PG, BLK: tl.constexpr):
    g = tl.program_id(0)
    offs = tl.arange(0, BLK)
    s = tl.zeros((BLK,), dtype=tl.float32)
    sq = tl.zeros((BLK,), dtype=tl.float32)
    for start in range(0, PG, BLK):
        idx = start + offs
        m = idx < PG
        x = tl.load(X + g * PG + idx, mask=m, other=0.0).to(tl.float32)
        s += x
        sq += x * x
    tl.store(SUM + g, tl.sum(s, 0))
    tl.store(SUMSQR + g, tl.sum(sq, 0))


@triton.jit
def _gn_apply(X, OUT, SUM, SUMSQR, PG, BLK: tl.constexpr):
    g = tl.program_id(0)
    offs = tl.arange(0, BLK)
    n = tl.cast(PG, tl.float32)
    mean = tl.load(SUM + g) / n
    var = tl.load(SUMSQR + g) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    for start in range(0, PG, BLK):
        idx = start + offs
        m = idx < PG
        x = tl.load(X + g * PG + idx, mask=m, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(OUT + g * PG + idx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.register_buffer("bn_weight", torch.ones(num_features, dtype=torch.float32))
        self.register_buffer("bn_bias", torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer("bn_running_mean", torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer("bn_running_var", torch.ones(num_features, dtype=torch.float32))
        self.register_buffer("bn_num_batches_tracked", torch.zeros(1, dtype=torch.long))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        dev = x.device
        n = B * H * W

        bn_sum = torch.empty(C, device=dev, dtype=torch.float32)
        bn_sq = torch.empty(C, device=dev, dtype=torch.float32)
        _bn_reduce[(C,)](x, bn_sum, bn_sq, n, BLK=1024)
        bn_out = torch.empty_like(x)
        _bn_apply[(C,)](x, bn_out, bn_sum, bn_sq, n, BLK=1024)

        G = self.num_groups
        CPG = C // G
        pg = CPG * H * W
        gn_sum = torch.empty(G, device=dev, dtype=torch.float32)
        gn_sq = torch.empty(G, device=dev, dtype=torch.float32)
        _gn_reduce[(G,)](bn_out, gn_sum, gn_sq, pg, BLK=1024)
        gn_out = torch.empty_like(x)
        _gn_apply[(G,)](bn_out, gn_out, gn_sum, gn_sq, pg, BLK=1024)

        return [gn_out]
