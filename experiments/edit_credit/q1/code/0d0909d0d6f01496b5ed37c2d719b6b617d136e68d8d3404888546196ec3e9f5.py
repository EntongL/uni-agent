import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(xp, wptr, bptr, outp, C, H, M, eps, AFFINE: tl.constexpr):
    pid = tl.program_id(0)
    g = pid % C
    c0 = g * M
    off_m = tl.arange(0, M)
    base = xp + c0 + off_m
    ptr0 = base
    msum = tl.zeros((M,), tl.float32)
    qsum = tl.zeros((M,), tl.float32)
    for _ in range(H):
        x = tl.load(ptr0).to(tl.float32)
        msum += x
        qsum += x * x
        ptr0 += M
    mean = tl.sum(msum) / (H * M)
    var = tl.sum(qsum) / (H * M) - mean * mean
    rstd = tl.rsqrt(var + eps)
    if AFFINE:
        wg = tl.load(wptr + g)
        bg = tl.load(bptr + g)
    else:
        wg = 1.0
        bg = 0.0
    base2 = outp + c0 + off_m
    ptr1 = base2
    for _ in range(H):
        x = tl.load(ptr1).to(tl.float32)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * wg + bg
        tl.store(ptr1, y.to(x.dtype))
        ptr1 += M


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
        M = H * W
        out = torch.empty_like(x)
        grid = (N * C,)
        _gn_fwd_kernel[grid](
            x, self.weight, self.bias, out,
            C, H, M, self.eps, AFFINE=self.affine,
        )
        return out
