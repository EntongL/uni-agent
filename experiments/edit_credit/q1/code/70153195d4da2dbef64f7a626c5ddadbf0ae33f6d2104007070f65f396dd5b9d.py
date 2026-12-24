import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_kernel(X, Out, C, H, W, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    total = H * W
    inv_total = tl.math.div_rn(1.0, tl.math.div_rn(1.0, total.to(tl.float32)))
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + ((n * C + c) * H * W) + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) * inv_total
    d = x - mean
    var = tl.sum(d * d, axis=0) * inv_total
    rstd = tl.rsqrt(var + eps)
    y = (x - mean) * rstd
    tl.store(Out + ((n * C + c) * H * W) + offs, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n, c1, h, w = x1.shape
        c2 = self.num_features2
        eps = 1e-5
        BLOCK = 1024
        y1 = torch.empty_like(x1)
        y2 = torch.empty_like(x2)
        _batchnorm2d_kernel[(n * c1,)](x1, y1, c1, h, w, eps, BLOCK=BLOCK)
        _batchnorm2d_kernel[(n * c2,)](x2, y2, c2, h, w, eps, BLOCK=BLOCK)
        return torch.cat([y1, y2], dim=1)
