import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_kernel(X, Out, Weight, Bias, RMean, RVar, N, C1, C2, BLOCK: tl.constexpr):
    # grid: (C1+C2, spatial_tiles)
    c = tl.program_id(0)
    tile = tl.program_id(1)
    if c < C1:
        src = X
        wt = tl.load(Weight + c)
        bt = tl.load(Bias + c)
        mean = tl.load(RMean + c)
        var = tl.load(RVar + c)
        src_c = c
        out_c = c
    else:
        # x2 is a separate tensor; we pass it via a second pointer.
        # Handled by a second launch instead.
        src = X
        wt = tl.load(Weight + c)
        bt = tl.load(Bias + c)
        mean = tl.load(RMean + c)
        var = tl.load(RVar + c)
        src_c = c
        out_c = c
    base = src_c * N
    rstd = tl.rsqrt(var + 1e-5)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(src + base + off, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * wt + bt
    tl.store(Out + (out_c * N) + off, y.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _bn_apply_x1(X, Out, Weight, Bias, RMean, RVar, N, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    tile = tl.program_id(1)
    base = c * N
    wt = tl.load(Weight + c)
    bt = tl.load(Bias + c)
    mean = tl.load(RMean + c)
    var = tl.load(RVar + c)
    rstd = tl.rsqrt(var + 1e-5)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(X + base + off, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * wt + bt
    tl.store(Out + (c * N) + off, y.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _bn_apply_x2(X, Out, Weight, Bias, RMean, RVar, N, C1, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    tile = tl.program_id(1)
    base = c * N
    wt = tl.load(Weight + c)
    bt = tl.load(Bias + c)
    mean = tl.load(RMean + c)
    var = tl.load(RVar + c)
    rstd = tl.rsqrt(var + 1e-5)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(X + base + off, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * wt + bt
    tl.store(Out + ((C1 + c) * N) + off, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        c1 = self.num_features1
        c2 = self.num_features2
        B, _, H, W = x1.shape
        N = H * W

        out = torch.empty((B, c1 + c2, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 1024
        spatial_tiles = (N + BLOCK - 1) // BLOCK

        # Use running stats (eval-mode BatchNorm semantics)
        _bn_apply_x1[(c1, spatial_tiles)](
            x1, out, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var, N, BLOCK=BLOCK)
        _bn_apply_x2[(c2, spatial_tiles)](
            x2, out, self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var, N, c1, BLOCK=BLOCK)
        return out
