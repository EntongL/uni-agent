import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             N, C, D, H, W,
                             eps,
                             BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Base pointer for this (n, c) slice: shape (D, H, W)
    # x is (N, C, D, H, W) contiguous
    spatial_size = D * H * W
    base = X + (pid_n * C + pid_c) * spatial_size

    # Compute mean and variance over all spatial elements
    _sum = tl.zeros((), dtype=X.dtype.element_ty)
    _sq_sum = tl.zeros((), dtype=X.dtype.element_ty)

    for start in range(0, spatial_size, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < spatial_size
        vals = tl.load(base + offsets, mask=mask)
        _sum += tl.sum(vals)
        _sq_sum += tl.sum(vals * vals)

    _mean = _sum / spatial_size
    _var = _sq_sum / spatial_size - _mean * _mean

    rstd = 1.0 / tl.sqrt(_var + eps)

    # Normalize and store
    for start in range(0, spatial_size, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < spatial_size
        vals = tl.load(base + offsets, mask=mask)
        normed = (vals - _mean) * rstd
        out_base = OUT + (pid_n * C + pid_c) * spatial_size
        tl.store(out_base + offsets, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

    def forward(self, x):
        N, C, D, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        spatial_size = D * H * W
        BLOCK_SIZE = triton.next_power_of_2(spatial_size)
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024
        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x, out,
            N, C, D, H, W,
            self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
