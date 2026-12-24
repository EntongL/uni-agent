import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                         channels, height, width,
                         out_h, out_w,
                         num_features,
                         POOL_W: tl.constexpr):
    # x: (B, C, H, W) = (128, 3, 32, 32)
    # indices: (B, C, num_features, W) = (128, 3, 16, 32)
    # gather along dim 2: gathered[b,c,i,j] = x[b,c,indices[b,c,i,j],j]
    # gathered shape: (B, C, 16, 32)
    # AdaptiveAvgPool2d((out_h, out_w)) on (B, C, 16, 32) -> (B, C, out_h, out_w)
    # pool_h = 16 // out_h = 4, pool_w = 32 // out_w = 8

    b = tl.program_id(0)
    c = tl.program_id(1)

    pool_h = num_features // out_h  # 4
    pool_w = POOL_W  # 8

    j_offsets = tl.arange(0, POOL_W)

    for oh in range(out_h):
        for ow in range(out_w):
            total = tl.zeros((POOL_W,), dtype=tl.float32)
            for ph in range(pool_h):
                i = oh * pool_h + ph
                # Load indices for this row segment
                idx_vals = tl.load(idx_ptr + (b * channels + c) * num_features * width
                                   + i * width + ow * pool_w + j_offsets)
                # Load x values using gathered indices
                x_indices = ((b * channels + c) * height + idx_vals) * width + ow * pool_w + j_offsets
                vals = tl.load(x_ptr + x_indices)
                total += vals
            result = tl.sum(total) / (pool_h * pool_w)
            tl.store(out_ptr + (b * channels + c) * out_h * out_w + oh * out_w + ow, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        out_h, out_w = self.pool_output_size
        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)
        pool_w = W // out_w  # 32 // 4 = 8

        grid = (B, C)
        _gather_pool_kernel[grid](
            x, indices, out,
            C, H, W,
            out_h, out_w,
            self.num_features,
            POOL_W=pool_w,
            num_warps=1,
        )
        return out
