import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_3d_kernel(X, OUT,
                             N, C, D, H, W,
                             eps,
                             SPATIAL_SIZE,
                             INNER_BLOCK: tl.constexpr,
                             NUM_CHUNKS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    spatial_size = SPATIAL_SIZE
    base = X + (pid_n * C + pid_c) * spatial_size

    inner_offs = tl.arange(0, INNER_BLOCK)

    # Chunked reduction for mean
    total_sum = tl.zeros((INNER_BLOCK,), dtype=X.dtype.element_ty)
    for chunk_id in range(0, NUM_CHUNKS):
        chunk_start = chunk_id * INNER_BLOCK
        chunk_mask = (chunk_start + inner_offs) < spatial_size
        chunk_vals = tl.load(base + chunk_start + inner_offs, mask=chunk_mask, other=0.0)
        total_sum += chunk_vals

    mean = tl.sum(total_sum) / spatial_size

    # Second pass for variance
    total_sq = tl.zeros((INNER_BLOCK,), dtype=X.dtype.element_ty)
    for chunk_id in range(0, NUM_CHUNKS):
        chunk_start = chunk_id * INNER_BLOCK
        chunk_mask = (chunk_start + inner_offs) < spatial_size
        chunk_vals = tl.load(base + chunk_start + inner_offs, mask=chunk_mask, other=0.0)
        diff = tl.where(chunk_mask, chunk_vals - mean, 0.0)
        total_sq += diff * diff

    var = tl.sum(total_sq) / spatial_size
    rstd = tl.rsqrt(var + eps)

    # Normalize and store
    out_base = OUT + (pid_n * C + pid_c) * spatial_size
    for chunk_id in range(0, NUM_CHUNKS):
        chunk_start = chunk_id * INNER_BLOCK
        chunk_mask = (chunk_start + inner_offs) < spatial_size
        chunk_vals = tl.load(base + chunk_start + inner_offs, mask=chunk_mask, other=0.0)
        normed = (chunk_vals - mean) * rstd
        tl.store(out_base + chunk_start + inner_offs, normed, mask=chunk_mask)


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
        INNER_BLOCK = 16
        NUM_CHUNKS = (spatial_size + INNER_BLOCK - 1) // INNER_BLOCK
        grid = (N, C)
        _instance_norm_3d_kernel[grid](
            x, out,
            N, C, D, H, W,
            self.eps,
            spatial_size,
            INNER_BLOCK=INNER_BLOCK,
            NUM_CHUNKS=NUM_CHUNKS,
        )
        return out
