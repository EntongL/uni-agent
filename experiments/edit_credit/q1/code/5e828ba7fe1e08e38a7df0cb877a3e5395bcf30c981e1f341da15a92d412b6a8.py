import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _compute_stats_kernel(X, Mean, Var, N, C, H, W, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    total = N * H * W
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        w = idx % W
        rem = idx // W
        h = rem % H
        n = rem // H
        addr = ((n * C + c) * H + h) * W + w
        x = tl.load(X + addr)
        s += tl.sum(x)
        sq += tl.sum(x * x)
    mean = s / total
    var = sq / total - mean * mean
    tl.store(Mean + c, mean)
    tl.store(Var + c, var)


@triton.jit
def _norm_and_addcmul_kernel(X, Out, Weight, Bias, Mean, Var, eps, N, C, H, W, BLOCK: tl.constexpr):
    # each row is one (n, c, h) slice of length W
    num_rows = N * C * H
    npg = tl.num_programs(0)
    for row_base in range(tl.program_id(0), num_rows, npg):
        row = row_base
        # row indexes (n, c, h): row = (n*C + c)*H + h
        h = row % H
        nc = row // H
        c = nc % C
        n = nc // C
        base = ((n * C + c) * H + h) * W
        x = tl.load(X + base + tl.arange(0, BLOCK))
        mean = tl.load(Mean + c)
        var = tl.load(Var + c)
        inv = tl.rsqrt(var + eps)
        y = (x - mean) * inv
        wgt = tl.load(Weight + c)
        b = tl.load(Bias + c)
        y = y * wgt + b
        out = y + y * y
        tl.store(Out + base + tl.arange(0, BLOCK), out)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        self.num_features = num_features
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)
        _compute_stats_kernel[(C,)](x, mean, var, N, C, H, W, BLOCK=1024)
        _norm_and_addcmul_kernel[(256,)](
            x, out, self.weight, self.bias, mean, var,
            self.eps, N, C, H, W, BLOCK=W
        )
        return out
