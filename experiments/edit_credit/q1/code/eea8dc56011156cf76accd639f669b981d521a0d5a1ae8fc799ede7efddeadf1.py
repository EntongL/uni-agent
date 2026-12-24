import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(X, W, B, OUT, SCALE, N, eps, AFFINE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xp = X + base + offs
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(SCALE).to(tl.float32)
    xm = tl.minimum(x, sc)
    mean = tl.sum(xm, 0) / N
    d = tl.where(mask, xm - mean, 0.0)
    var = tl.sum(d * d, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = d * rstd
    if AFFINE:
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
        xn = xn * w + b
    tl.store(OUT + base + offs, xn.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        self.scale = nn.Parameter(torch.tensor([2.0]))
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.num_features))
            self.bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = self.num_features
        BS = triton.next_power_of_2(N)
        if BS > 32768:
            BS = 32768
        grid = (x.numel() // N,)
        _ln_kernel[grid](
            x, self.weight, self.bias, out, self.scale,
            N, self.eps, AFFINE=self.elementwise_affine, BLOCK_SIZE=BS,
        )
        return out
