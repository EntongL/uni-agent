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

    spatial_size = D * H * W
    base = X + (pid_n * C + pid_c) * spatial_size

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < spatial_size

    # Load all spatial elements at once (spatial_size <= BLOCK_SIZE)
    vals = tl.load(base + offs, mask=mask, other=0.0)

    mean = tl.sum(vals) / spatial_size
    centered = vals - mean
    var = tl.sum(centered * centered) / spatial_size
    rstd = 1.0 / tl.sqrt(var + eps)

    normed = centered * rstd
    out_base = OUT + (pid_n * C + pid_c) * spatial_size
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
        x = x.contiguous()
        out = torch.empty_like(x)
        spatial_size = D * H * W
        BLOCK_SIZE = triton.next_power_of_2(spatial_size)
        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x, out,
            N, C, D, H, W,
            self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
