import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, eps,
                      C, spatial, N,
                      BLK_SP: tl.constexpr,
                      AFFINE: tl.constexpr):
    pid = tl.program_id(0)
    c = pid
    x0 = x_ptr + c * spatial
    wsum = tl.zeros((BLK_SP,), dtype=tl.float32)
    ss = tl.zeros((BLK_SP,), dtype=tl.float32)
    offs = tl.arange(0, BLK_SP)
    for n in range(N):
        base = n * C * spatial + c * spatial
        for sp in range(0, spatial, BLK_SP):
            mask = (sp + offs) < spatial
            val = tl.load(x_ptr + base + sp + offs, mask=mask, other=0.0)
            wsum += val
            ss += val * val
    mean = tl.sum(wsum) / spatial
    var = tl.sum(ss) / spatial - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for n in range(N):
        base = n * C * spatial + c * spatial
        for sp in range(0, spatial, BLK_SP):
            mask = (sp + offs) < spatial
            val = tl.load(x_ptr + base + sp + offs, mask=mask, other=0.0)
            nv = (val - mean) * rstd
            if AFFINE:
                w = tl.load(w_ptr + c)
                b = tl.load(b_ptr + c)
                nv = nv * w + b
            tl.store(out_ptr + base + sp + offs, nv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        orig_shape = x.shape
        ndim = x.dim()
        if ndim == 4:
            N, C, H, W = orig_shape
            spatial = H * W
            x2d = x.contiguous().view(N, C, spatial)
        else:
            N, C = orig_shape[0], orig_shape[1]
            spatial = x.numel() // (N * C)
            x2d = x.contiguous().view(N, C, spatial)
        out = torch.empty_like(x2d)
        BLK_SP = 256
        grid = (C,)
        _groupnorm_kernel[grid](
            x2d, self.weight, self.bias, out, self.eps,
            C, spatial, N,
            BLK_SP=BLK_SP, AFFINE=self.affine,
        )
        return out.view(orig_shape)
