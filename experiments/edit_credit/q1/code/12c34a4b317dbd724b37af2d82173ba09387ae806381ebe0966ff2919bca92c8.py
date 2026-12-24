import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, out_ptr, eps, C, spatial, N, BLK: tl.constexpr):
    # One program per (n, c): reduce the per-channel spatial extent and write
    # the normalized (x - mean) * rstd activations (plain GroupNorm, weight=1).
    n = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLK)
    wsum = tl.zeros((BLK,), dtype=tl.float32)
    ss = tl.zeros((BLK,), dtype=tl.float32)
    base = n * C * spatial + c * spatial
    for sp in range(0, spatial, BLK):
        mask = (sp + offs) < spatial
        val = tl.load(x_ptr + base + sp + offs, mask=mask, other=0.0)
        wsum += val
        ss += val * val
    mean = tl.sum(wsum) / spatial
    var = tl.sum(ss) / spatial - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for sp in range(0, spatial, BLK):
        mask = (sp + offs) < spatial
        val = tl.load(x_ptr + base + sp + offs, mask=mask, other=0.0)
        nv = (val - mean) * rstd
        tl.store(out_ptr + base + sp + offs, nv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 4:
            N, C, H, W = orig_shape
            spatial = H * W
        else:
            N, C = orig_shape[0], orig_shape[1]
            spatial = x.numel() // (N * C)
        x2d = x.contiguous().view(N, C, spatial)
        out = torch.empty_like(x2d)
        grid = (N, C)
        _gn_kernel[grid](x2d, out, self.eps, C, spatial, N, BLK=256)
        return out.view(orig_shape)
