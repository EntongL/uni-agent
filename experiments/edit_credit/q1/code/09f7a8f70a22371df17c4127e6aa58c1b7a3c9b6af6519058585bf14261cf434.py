import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fused_kernel(X, Out, Weight, Bias, N, C, HW, eps,
                     BS: tl.constexpr, AFFINE: tl.constexpr):
    pid = tl.program_id(0)
    NGP = tl.num_programs(0)
    total = N * C  # number of groups; group g == (n=g//C, c=g%C), contiguous window g*HW
    g = pid
    while g < total:
        c = g - (g // C) * C
        base = g * HW
        ssum = tl.zeros((), dtype=tl.float32)
        s2sum = tl.zeros((), dtype=tl.float32)
        for start in tl.range(0, HW, BS):
            o = start + tl.arange(0, BS)
            mk = o < HW
            v = tl.load(X + base + o, mask=mk, other=0.0).to(tl.float32)
            ssum += tl.sum(v)
            s2sum += tl.sum(v * v)
        m = ssum / HW
        var = tl.maximum(s2sum / HW - m * m, 0.0)
        rr = 1.0 / tl.sqrt(var + eps)
        if AFFINE:
            wv = tl.load(Weight + c).to(tl.float32)
            bv = tl.load(Bias + c).to(tl.float32)
        for start in tl.range(0, HW, BS):
            o = start + tl.arange(0, BS)
            mk = o < HW
            v = tl.load(X + base + o, mask=mk, other=0.0).to(tl.float32)
            y = (v - m) * rr
            if AFFINE:
                y = y * wv + bv
            tl.store(Out + base + o, y, mask=mk)
        g += NGP


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.eps
        dev = x.device
        x = x.contiguous()
        out = torch.empty_like(x)
        grid = (256,)
        _gn_fused_kernel[grid](x, out, self.weight, self.bias,
                               N, C, HW, eps, BS=1024, AFFINE=self.affine)
        return out
