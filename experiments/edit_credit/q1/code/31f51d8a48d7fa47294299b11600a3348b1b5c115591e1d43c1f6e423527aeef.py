import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             C, spatial_size,
                             eps,
                             BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    x_base = X + (pid_n * C + pid_c) * spatial_size
    out_base = OUT + (pid_n * C + pid_c) * spatial_size

    # Pass 1: compute sum and sum_of_squares
    total_sum = tl.zeros((), dtype=X.dtype.element_ty)
    total_sq_sum = tl.zeros((), dtype=X.dtype.element_ty)

    for start in range(0, spatial_size, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < spatial_size
        vals = tl.load(x_base + offsets, mask=mask, other=0.0)
        total_sum += tl.sum(vals)
        total_sq_sum += tl.sum(vals * vals)

    mean = total_sum / spatial_size
    var = total_sq_sum / spatial_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize
    for start in range(0, spatial_size, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < spatial_size
        vals = tl.load(x_base + offsets, mask=mask, other=0.0)
        normalized = (vals - mean) * rstd
        tl.store(out_base + offsets, normalized, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

    def forward(self, x):
        N, C, D, H, W = x.shape
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)

        spatial_size = D * H * W
        BLOCK_SIZE = min(triton.next_power_of_2(spatial_size), 1024)

        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x_contig, out,
            C, spatial_size,
            self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
