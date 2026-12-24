import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             eps,
                             N, C, D, H, W,
                             SPATIAL: tl.constexpr,
                             BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Base pointer for x[n, c, :, :, :]
    base = X + (pid_n * C + pid_c) * SPATIAL

    # Load all spatial elements and compute mean and var
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < SPATIAL

    x = tl.load(base + offs, mask=mask)

    mean = tl.sum(x, axis=0) / SPATIAL
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / SPATIAL

    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize and store
    normed = (x - mean) * rstd
    out_base = OUT + (pid_n * C + pid_c) * SPATIAL
    tl.store(out_base + offs, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

    def forward(self, x):
        N, C, D, H, W = x.shape
        SPATIAL = D * H * W
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)

        # Choose block size as power of 2 >= SPATIAL
        BLOCK_SIZE = triton.next_power_of_2(SPATIAL)

        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x_contig, out,
            self.eps,
            N, C, D, H, W,
            SPATIAL=SPATIAL,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
