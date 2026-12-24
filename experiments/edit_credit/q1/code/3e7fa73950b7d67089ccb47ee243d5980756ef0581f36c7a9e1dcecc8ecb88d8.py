import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             N, C, D, H, W,
                             EPS,
                             SPATIAL_SIZE,
                             BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Base pointer for x[n, c, :, :, :]
    base = X + (pid_n * C + pid_c) * SPATIAL_SIZE

    # Compute mean and var over spatial dimensions
    _mean = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    _sq_sum = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    offs = tl.arange(0, BLOCK_SIZE)
    total_mask = offs < SPATIAL_SIZE

    # Load and compute sum
    x_vals = tl.load(base + offs, mask=total_mask, other=0.0)
    _mean = tl.sum(x_vals, axis=0)
    _sq_sum = tl.sum(x_vals * x_vals, axis=0)

    mean = _mean / SPATIAL_SIZE
    var = _sq_sum / SPATIAL_SIZE - mean * mean

    rstd = 1.0 / tl.sqrt(var + EPS)

    # Normalize and store
    normalized = (x_vals - mean) * rstd
    out_base = OUT + (pid_n * C + pid_c) * SPATIAL_SIZE
    tl.store(out_base + offs, normalized, mask=total_mask)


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
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)

        # Choose block size as power of 2 >= spatial_size
        BLOCK_SIZE = triton.next_power_of_2(spatial_size)

        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x_contig, out,
            N, C, D, H, W,
            self.eps,
            spatial_size,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
