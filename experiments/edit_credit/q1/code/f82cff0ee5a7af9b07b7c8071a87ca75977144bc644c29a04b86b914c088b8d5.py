import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             N, C, D, H, W,
                             eps,
                             SPATIAL: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    # Base pointer for x[n, c, :, :, :]
    base = X + (pid_n * C + pid_c) * SPATIAL

    # Load all spatial elements and compute mean and var
    offs = tl.arange(0, SPATIAL)
    x_vals = tl.load(base + offs)

    mean = tl.sum(x_vals) / SPATIAL
    centered = x_vals - mean
    var = tl.sum(centered * centered) / SPATIAL

    inv_std = 1.0 / tl.sqrt(var + eps)

    # Normalize and store
    normalized = centered * inv_std
    out_base = OUT + (pid_n * C + pid_c) * SPATIAL
    tl.store(out_base + offs, normalized)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

    def forward(self, x):
        N, C, D, H, W = x.shape
        spatial = D * H * W
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)

        # Launch one program per (n, c) pair
        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x_contig, out,
            N, C, D, H, W,
            self.eps,
            SPATIAL=spatial,
        )
        return out
