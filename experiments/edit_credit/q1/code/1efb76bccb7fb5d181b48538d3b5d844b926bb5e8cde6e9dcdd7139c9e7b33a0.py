import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_addcmul_kernel(X, Out, Weight, Bias, eps, N, C, H, W, NH_BLOCK: tl.constexpr):
    # grid = C programs, one per channel
    c = tl.program_id(0)
    total = N * H * W
    # Pass 1: compute mean and var for channel c
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, N * H, NH_BLOCK):
        for i in tl.range(0, NH_BLOCK):
            nh = off + i
            h = nh % H
            n = nh // H
            base = ((n * C + c) * H + h) * W
            x = tl.load(X + base + tl.arange(0, W))
            s += tl.sum(x)
            sq += tl.sum(x * x)
    mean = s / total
    var = sq / total - mean * mean
    inv = tl.rsqrt(var + eps)
    wgt = tl.load(Weight + c)
    b = tl.load(Bias + c)
    # Pass 2: normalize and apply addcmul
    for off in range(0, N * H, NH_BLOCK):
        for i in tl.range(0, NH_BLOCK):
            nh = off + i
            h = nh % H
            n = nh // H
            base = ((n * C + c) * H + h) * W
            x = tl.load(X + base + tl.arange(0, W))
            y = (x - mean) * inv
            y = y * wgt + b
            out = y + y * y
            tl.store(Out + base + tl.arange(0, W), out)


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
        _bn_addcmul_kernel[(C,)](
            x, out, self.weight, self.bias,
            self.eps, N, C, H, W, NH_BLOCK=1
        )
        return out
