import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(xp, wptr, bptr, outp, L, eps, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * L
    off = tl.arange(0, BLOCK)
    msum = tl.zeros((BLOCK,), tl.float32)
    qsum = tl.zeros((BLOCK,), tl.float32)
    for start in tl.range(0, L, BLOCK):
        i = start + off
        x = tl.load(xp + base + i, mask=i < L, other=0.0).to(tl.float32)
        msum += x
        qsum += x * x
    mean = tl.sum(msum) / L
    var = tl.sum(qsum) / L - mean * mean
    rstd = tl.rsqrt(var + eps)
    if AFFINE:
        wg = tl.load(wptr + pid)
        bg = tl.load(bptr + pid)
    else:
        wg = 1.0
        bg = 0.0
    for start in tl.range(0, L, BLOCK):
        i = start + off
        x = tl.load(xp + base + i, mask=i < L, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * wg + bg
        tl.store(outp + base + i, y.to(x.dtype), mask=i < L)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.register_parameter("weight", nn.Parameter(torch.ones(num_features)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(num_features)))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        L = H * W
        out = torch.empty_like(x)
        grid = (N * C,)
        _gn_fwd_kernel[grid](
            x, self.weight, self.bias, out, L, self.eps,
            AFFINE=self.affine, BLOCK=1024,
        )
        return out
