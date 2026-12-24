import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_leakyrelu_bn_kernel(X, W, B, Y, Bn, C, L, AFFINE: tl.constexpr,
                               BLOCK_SIZE: tl.constexpr):
    # One program per channel c. X is (B, C, L) contiguous, B = Bn.
    # Element (b, c, l) is at flat index (b * C + c) * L + l.
    c = tl.program_id(0)
    # Pass 1: LeakyReLU + mean over (B, L).
    total = tl.zeros((), dtype=tl.float32)
    for b in range(0, Bn):
        base = X + (b * C + c) * L
        for start in range(0, L, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < L
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.where(x < 0, x * 0.01, x)
            total += tl.sum(y)
    mean = total / (Bn * L)
    # Pass 2: variance = mean((y - mean)^2) over (B, L).
    total_sq = tl.zeros((), dtype=tl.float32)
    for b in range(0, Bn):
        base = X + (b * C + c) * L
        for start in range(0, L, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < L
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.where(x < 0, x * 0.01, x)
            d = y - mean
            total_sq += tl.sum(d * d)
    var = total_sq / (Bn * L)
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    # Pass 3: normalize + affine, write to Y.
    for b in range(0, Bn):
        base = (b * C + c) * L
        for start in range(0, L, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < L
            x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.where(x < 0, x * 0.01, x)
            xn = (y - mean) * rstd
            if AFFINE:
                w = tl.load(W + c)
                bb = tl.load(B + c)
                out = xn * w + bb
            else:
                out = xn
            tl.store(Y + base + offs, out.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super().__init__()
        self.in_features = in_features
        self.scaling_factor = scaling_factor
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))
        self.register_buffer("running_mean", torch.zeros(in_features))
        self.register_buffer("running_var", torch.ones(in_features))
        self.num_batches_tracked = torch.tensor(0, dtype=torch.int64)

    def forward(self, x):
        x = x.contiguous()
        C = self.in_features
        if x.dim() == 2:
            Bn, Cdim = x.shape
            L = 1
        else:
            Bn, Cdim, L = x.shape
        out = torch.empty_like(x)
        _fused_leakyrelu_bn_kernel[(C,)](
            x, self.weight, self.bias, out, Bn, C, L,
            AFFINE=self.affine, BLOCK_SIZE=256)
        return out
