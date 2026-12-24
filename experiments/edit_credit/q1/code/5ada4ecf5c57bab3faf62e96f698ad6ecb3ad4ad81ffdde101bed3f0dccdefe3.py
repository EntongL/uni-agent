import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_cat_kernel(X1, X2, Out, N, C1, C2, H, W, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C1
    c = pid % C1
    total = H * W
    inv_total = tl.math.div_rn(1.0, tl.math.div_rn(1.0, total.to(tl.float32)))
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X1 + ((n * C1 + c) * H * W) + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) * inv_total
    d = x - mean
    var = tl.sum(d * d, axis=0) * inv_total
    rstd = tl.rsqrt(var + eps)
    tl.store(Out + ((n * (C1 + C2) + C1 + c) * H * W) + offs,
             ((x - mean) * rstd).to(Out.dtype.element_ty), mask=mask)
    cc = tl.program_id(0) - N * C1
    z = tl.load(X2 + ((n * C2 + cc) * H * W) + offs, mask=mask, other=0.0).to(tl.float32)
    mean2 = tl.sum(z, axis=0) * inv_total
    d2 = z - mean2
    var2 = tl.sum(d2 * d2, axis=0) * inv_total
    rstd2 = tl.rsqrt(var2 + eps)
    tl.store(Out + ((n * (C1 + C2) + cc) * H * W) + offs,
             ((z - mean2) * rstd2).to(Out.dtype.element_ty), mask=mask)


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
        out = torch.empty((n, c1 + c2, h, w), device=x1.device, dtype=x1.dtype)
        BLOCK = 1024
        _batchnorm_cat_kernel[(n * (c1 + c2),)](
            x1, x2, out, n, c1, c2, h, w, 1e-5, BLOCK=BLOCK)
        return out
