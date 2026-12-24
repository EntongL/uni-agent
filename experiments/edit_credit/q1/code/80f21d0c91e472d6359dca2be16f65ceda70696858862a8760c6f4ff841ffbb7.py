import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_fused(X1, X2, Mean1, Var1, Mean2, Var2, B, N, C1, C2, BLOCK: tl.constexpr):
    # grid: (C1 + C2,)
    c = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    if c < C1:
        for b in range(0, B):
            base = b * C1 * N + c * N
            for off in range(0, N, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                m = idx < N
                v = tl.load(X1 + base + idx, mask=m, other=0.0).to(tl.float32)
                total += tl.sum(v)
                sq += tl.sum(v * v)
        total_n = B * N
        mean = total / total_n
        var = sq / total_n - mean * mean
        tl.store(Mean1 + c, mean)
        tl.store(Var1 + c, var)
    else:
        c2 = c - C1
        for b in range(0, B):
            base = b * C2 * N + c2 * N
            for off in range(0, N, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                m = idx < N
                v = tl.load(X2 + base + idx, mask=m, other=0.0).to(tl.float32)
                total += tl.sum(v)
                sq += tl.sum(v * v)
        total_n = B * N
        mean = total / total_n
        var = sq / total_n - mean * mean
        tl.store(Mean2 + c2, mean)
        tl.store(Var2 + c2, var)


@triton.jit
def _bn_apply_fused(X1, X2, Out, Mean1, Var1, Mean2, Var2, W1, B1, W2, B2,
                    Bsz, N, C1, C2, Ctot, BLOCK: tl.constexpr):
    # grid: (C1 + C2, B, spatial_tiles)
    c = tl.program_id(0)
    b = tl.program_id(1)
    tile = tl.program_id(2)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    if c < C1:
        base = b * C1 * N + c * N
        v = tl.load(X1 + base + off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean1 + c)
        var = tl.load(Var1 + c)
        wt = tl.load(W1 + c)
        bt = tl.load(B1 + c)
        out_c = c
    else:
        c2 = c - C1
        base = b * C2 * N + c2 * N
        v = tl.load(X2 + base + off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean2 + c2)
        var = tl.load(Var2 + c2)
        wt = tl.load(W2 + c2)
        bt = tl.load(B2 + c2)
        out_c = c
    rstd = tl.rsqrt(var + 1e-5)
    y = (v - mean) * rstd * wt + bt
    out_base = b * Ctot * N + out_c * N
    tl.store(Out + out_base + off, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.c1 = num_features1
        self.c2 = num_features2
        self.w1 = nn.Parameter(torch.ones(num_features1))
        self.b1 = nn.Parameter(torch.zeros(num_features1))
        self.w2 = nn.Parameter(torch.ones(num_features2))
        self.b2 = nn.Parameter(torch.zeros(num_features2))

    def forward(self, x1, x2):
        c1 = self.c1
        c2 = self.c2
        B, _, H, W = x1.shape
        N = H * W
        dev = x1.device
        c_total = c1 + c2

        out = torch.empty((B, c_total, H, W), device=dev, dtype=x1.dtype)
        mean1 = torch.empty(c1, device=dev, dtype=torch.float32)
        var1 = torch.empty(c1, device=dev, dtype=torch.float32)
        mean2 = torch.empty(c2, device=dev, dtype=torch.float32)
        var2 = torch.empty(c2, device=dev, dtype=torch.float32)

        BLOCK = 1024
        spatial_tiles = (N + BLOCK - 1) // BLOCK

        _bn_stats_fused[(c1 + c2,)](
            x1, x2, mean1, var1, mean2, var2,
            B, N, c1, c2, BLOCK=BLOCK)

        _bn_apply_fused[(c1 + c2, B, spatial_tiles)](
            x1, x2, out, mean1, var1, mean2, var2,
            self.w1, self.b1, self.w2, self.b2,
            B, N, c1, c2, c_total, BLOCK=BLOCK)
        return out
