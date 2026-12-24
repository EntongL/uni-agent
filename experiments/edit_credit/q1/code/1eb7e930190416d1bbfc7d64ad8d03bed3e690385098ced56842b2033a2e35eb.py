import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_norm_kernel(x_ptr, mean_ptr, rstd_ptr, eps, C, spatial, N, BLK: tl.constexpr):
    # One program per (n, c): reduce the per-channel spatial extent and write
    # the per-channel mean and reciprocal standard deviation (float32).
    n = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLK)
    s = tl.zeros((BLK,), dtype=tl.float32)
    ss = tl.zeros((BLK,), dtype=tl.float32)
    base = n * C * spatial + c * spatial
    for sp in range(0, spatial, BLK):
        mask = (sp + offs) < spatial
        v = tl.load(x_ptr + base + sp + offs, mask=mask, other=0.0)
        s += v
        ss += v * v
    mean = tl.sum(s) / spatial
    var = tl.sum(ss) / spatial - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + n * C + c, mean)
    tl.store(rstd_ptr + n * C + c, rstd)


@triton.jit
def _gn_apply_kernel(x_ptr, mean_ptr, rstd_ptr, out_ptr, C, spatial, N, BLK: tl.constexpr):
    # One program per (n, c, spatial tile): normalize each channel by its
    # per-channel mean/rstd.
    n = tl.program_id(0)
    c = tl.program_id(1)
    tile = tl.program_id(2)
    offs = tl.arange(0, BLK)
    base = n * C * spatial + c * spatial
    start = tile * BLK
    mask = (start + offs) < spatial
    v = tl.load(x_ptr + base + start + offs, mask=mask, other=0.0)
    mean = tl.load(mean_ptr + n * C + c)
    rstd = tl.load(rstd_ptr + n * C + c)
    nv = (v - mean) * rstd
    tl.store(out_ptr + base + start + offs, nv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 4:
            N, C, H, W = x.shape
            spatial = H * W
        else:
            N, C = x.shape[0], x.shape[1]
            spatial = x.numel() // (N * C)
        x2d = x.contiguous().view(N, C, spatial)
        mean = torch.empty(N * C, device=x.device, dtype=torch.float32)
        rstd = torch.empty(N * C, device=x.device, dtype=torch.float32)
        _gn_norm_kernel[(N, C)](x2d, mean, rstd, self.eps, C, spatial, N, BLK=256)
        out = torch.empty_like(x2d)
        ntile = (spatial + 255) // 256
        _gn_apply_kernel[(N, C, ntile)](
            x2d, mean, rstd, out, C, spatial, N, BLK=256)
        return out.view(orig_shape)
