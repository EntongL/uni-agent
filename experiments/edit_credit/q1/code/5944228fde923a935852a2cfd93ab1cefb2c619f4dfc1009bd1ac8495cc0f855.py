import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             N, C, D, H, W,
                             eps,
                             BLOCK_DIHW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Base offset for x[n, c, :, :, :]
    base = X + (pid_n * C + pid_c) * D * H * W
    spatial_size = D * H * W

    # Compute mean and var over spatial dimensions
    _all_spatial_offs = tl.arange(0, BLOCK_DIHW)
    in_space_mask = _all_spatial_offs < spatial_size
    x_flat = tl.load(base + _all_spatial_offs, mask=in_space_mask, other=0.)

    mean = tl.sum(x_flat, axis=0) / spatial_size
    x_centered = tl.where(in_space_mask, x_flat - mean, 0.)
    var = tl.sum(x_centered * x_centered, axis=0) / spatial_size
    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize and store
    out_base = OUT + (pid_n * C + pid_c) * D * H * W
    normalized = x_centered * rstd
    tl.store(out_base + _all_spatial_offs, normalized, mask=in_space_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

    def forward(self, x):
        N, C, D, H, W = x.shape
        spatial_size = D * H * W
        BLOCK_DIHW = triton.next_power_of_2(spatial_size)
        out = torch.empty_like(x)
        _instance_norm_3d_kernel[(N, C)](
            x, out,
            N, C, D, H, W,
            self.eps,
            BLOCK_DIHW=BLOCK_DIHW,
        )
        return out
