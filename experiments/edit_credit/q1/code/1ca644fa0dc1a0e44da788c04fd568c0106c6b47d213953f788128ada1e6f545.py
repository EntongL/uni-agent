import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(X, W, B, Out, C, H, Wlen, eps, GROUPS, CPG,
               AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    # one program per (b, g): compute stats then normalize
    pid = tl.program_id(0)
    b = pid // GROUPS
    g = pid % GROUPS

    c0 = g * CPG
    base = b * C * H * Wlen

    csum = tl.zeros((BLOCK,), dtype=tl.float32)
    csum2 = tl.zeros((BLOCK,), dtype=tl.float32)
    count = 0
    for c in range(c0, c0 + CPG):
        for off in tl.range(0, H * Wlen, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < H * Wlen
            x = tl.load(X + base + c * H * Wlen + idx, mask=mask, other=0.0).to(tl.float32)
            x = tl.maximum(x, 0.0)
            csum += x
            csum2 += x * x
        count += H * Wlen

    mean = tl.sum(csum) / count
    var = tl.sum(csum2) / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for c in range(c0, c0 + CPG):
        for off in tl.range(0, H * Wlen, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < H * Wlen
            x = tl.load(X + base + c * H * Wlen + idx, mask=mask, other=0.0).to(tl.float32)
            x = tl.maximum(x, 0.0)
            y = (x - mean) * rstd
            if AFFINE:
                w = tl.load(W + c).to(tl.float32)
                bb = tl.load(B + c).to(tl.float32)
                y = y * w + bb
            tl.store(Out + base + c * H * Wlen + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.in_channels = in_channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        b, c, h, w = x.shape
        cpg = c // self.num_groups
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (b * self.num_groups,)
        _gn_kernel[grid](x, self.weight, self.bias, out, c, h, w,
                         self.eps, self.num_groups, cpg,
                         AFFINE=self.affine, BLOCK=BLOCK)
        return out
