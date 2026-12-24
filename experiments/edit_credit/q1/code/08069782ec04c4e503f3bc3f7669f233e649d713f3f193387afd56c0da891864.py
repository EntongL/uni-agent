import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_and_addcmul_kernel(X, Out, Weight, Bias, RMean, RVar, eps, N, C, H, W, BLOCK: tl.constexpr):
    num_rows = N * C * H
    npg = tl.num_programs(0)
    for row_base in range(tl.program_id(0), num_rows, npg):
        row = row_base
        w = row % W
        ch = (row // W) % H
        c = (row // (W * H)) % C
        n = row // (W * H * C)
        base = ((n * C + c) * H + ch) * W
        x = tl.load(X + base + tl.arange(0, BLOCK))
        mean = tl.load(RMean + c)
        var = tl.load(RVar + c)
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
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        _norm_and_addcmul_kernel[(256,)](
            x, out, self.weight, self.bias, self.running_mean, self.running_var,
            self.eps, N, C, H, W, BLOCK=W
        )
        return out
