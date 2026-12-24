import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(x_ptr, sum_ptr, sqsum_ptr, hw, N, C, eps, BLOCK: tl.constexpr):
    # one program per channel; accumulate sum and sumsq over H*W
    c = tl.program_id(0)
    base = x_ptr + c * hw
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    tl.store(sum_ptr + c, total)
    tl.store(sqsum_ptr + c, total_sq)


@triton.jit
def _bn2d_groupnorm_kernel(x_ptr, out_ptr, sum_ptr, sqsum_ptr,
                           hw, N, C, G, eps, BLOCK: tl.constexpr):
    # elementwise: batchnorm then groupnorm (affine-free)
    n = tl.program_id(0)
    c = tl.program_id(1)
    # batchnorm stats
    s = tl.load(sum_ptr + c)
    sq = tl.load(sqsum_ptr + c)
    mean = s / hw
    var = sq / hw - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # load this channel slice for the sample
    base = x_ptr + (n * C + c) * hw
    v = tl.load(base + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < hw, other=0.0).to(tl.float32)
    bn = (v - mean) * rstd
    # groupnorm: group of channels for this sample
    g = c // (C // G)
    # group size in elements = (C//G) * hw
    cpg = C // G
    gbase = x_ptr + (n * C + g * cpg) * hw
    gsum = tl.zeros((), dtype=tl.float32)
    gsq = tl.zeros((), dtype=tl.float32)
    for cc in range(g * cpg, (g + 1) * cpg):
        gv = tl.load(x_ptr + (n * C + cc) * hw + tl.arange(0, BLOCK),
                     mask=tl.arange(0, BLOCK) < hw, other=0.0).to(tl.float32)
        gsum += tl.sum(gv)
        gsq += tl.sum(gv * gv)
    gmean = gsum / (cpg * hw)
    gvar = gsq / (cpg * hw) - gmean * gmean
    grstd = tl.math.rsqrt(gvar + eps)
    result = (bn - gmean) * grstd
    tl.store(out_ptr + (n * C + c) * hw + tl.arange(0, BLOCK),
             result, mask=tl.arange(0, BLOCK) < hw)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        hw = H * W
        dev = x.device
        sum_ptr = torch.empty(C, device=dev, dtype=torch.float32)
        sqsum_ptr = torch.empty(C, device=dev, dtype=torch.float32)
        out = torch.empty_like(x)
        _bn2d_stats_kernel[(C,)](x, sum_ptr, sqsum_ptr, hw, N, C, self.eps,
                                 BLOCK=1024)
        BLOCK = 1024
        _bn2d_groupnorm_kernel[(N, C)](x, out, sum_ptr, sqsum_ptr, hw, N, C,
                                       self.num_groups, self.eps, BLOCK=BLOCK)
        return out
