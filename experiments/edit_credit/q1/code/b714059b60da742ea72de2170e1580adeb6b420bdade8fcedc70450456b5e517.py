import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             N, C, D, H, W,
                             EPS,
                             BLOCK_SIZE: tl.constexpr):
    # Each program handles one (n, c) instance
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    spatial_size = D * H * W
    # Base pointer for this (n, c) slice: x[n, c, :, :, :]
    # Layout: N, C, D, H, W contiguous
    # offset for (n, c) = (pid_n * C + pid_c) * D * H * W
    base = (pid_n * C + pid_c) * spatial_size

    # First pass: compute sum and sum_of_squares
    total_sum = tl.zeros((), dtype=X.dtype.element_ty)
    total_sq = tl.zeros((), dtype=X.dtype.element_ty)

    for start in range(0, spatial_size, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < spatial_size
        vals = tl.load(X + base + offsets, mask=mask)
        total_sum += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total_sum / spatial_size
    var = total_sq / spatial_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + EPS)

    # Second pass: normalize and store
    for start in range(0, spatial_size, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < spatial_size
        vals = tl.load(X + base + offsets, mask=mask)
        normalized = (vals - mean) * rstd
        tl.store(OUT + base + offsets, normalized, mask=mask)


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
        _instance_norm_3d_kernel[(N, C)](
            x_contig, out,
            N, C, D, H, W,
            self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
