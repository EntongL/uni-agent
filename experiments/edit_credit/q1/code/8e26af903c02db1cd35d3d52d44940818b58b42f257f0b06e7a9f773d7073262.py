import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats(X, Mean, Var, B, N, C, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for b in range(0, B):
        base = b * C * N + c * N
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < N
            v = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
            total += tl.sum(v)
            sq += tl.sum(v * v)
    total_n = B * N
    mean = total / total_n
    var = sq / total_n - mean * mean
    tl.store(Mean + c, mean)
    tl.store(Var + c, var)


@triton.jit
def _bn_apply(X, Out, Mean, Var, Weight, Bias, B, N, C_in, C_out, ChOffset, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    tile = tl.program_id(2)
    base = b * C_in * N + c * N
    mean = tl.load(Mean + c)
    var = tl.load(Var + c)
    rstd = tl.rsqrt(var + 1e-5)
    wt = tl.load(Weight + c)
    bt = tl.load(Bias + c)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(X + base + off, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * wt + bt
    out_c = c + ChOffset
    out_base = b * C_out * N + out_c * N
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

        _bn_stats[(c1,)](x1, mean1, var1, B, N, c1, BLOCK=BLOCK)
        _bn_stats[(c2,)](x2, mean2, var2, B, N, c2, BLOCK=BLOCK)

        _bn_apply[(c1, B, spatial_tiles)](
            x1, out, mean1, var1, self.w1, self.b1,
            B, N, c1, c_total, 0, BLOCK=BLOCK)
        _bn_apply[(c2, B, spatial_tiles)](
            x2, out, mean2, var2, self.w2, self.b2,
            B, N, c2, c_total, c1, BLOCK=BLOCK)
        return out
