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

    # Compute mean and var over all spatial elements
    _mean = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    _sq_sum = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    offs = tl.arange(0, BLOCK_SIZE)
    total_count = 0

    for start in range(0, spatial_size, BLOCK_SIZE):
        mask = (start + offs) < spatial_size
        vals = tl.load(base + start + offs, mask=mask)
        _mean += vals
        _sq_sum += vals * vals
        total_count += BLOCK_SIZE  # we'll divide by actual spatial_size later

    mean = tl.sum(_mean) / spatial_size
    # Var = E[x^2] - mean^2
    sq_mean = tl.sum(_sq_sum) / spatial_size
    var = sq_mean - mean * mean

    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize and store
    out_base = OUT + (pid_n * C + pid_c) * spatial_size
    for start in range(0, spatial_size, BLOCK_SIZE):
        mask = (start + offs) < spatial_size
        vals = tl.load(base + start + offs, mask=mask)
        normed = (vals - mean) * rstd
        tl.store(out_base + start + offs, normed, mask=mask)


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
        BLOCK_SIZE = min(triton.next_power_of_2(spatial_size), 1024)
        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x, out,
            N, C, D, H, W,
            self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
