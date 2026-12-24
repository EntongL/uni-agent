import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                         channels, height, width,
                         out_h, out_w,
                         num_features):
    # x: (B, C, H, W)
    # indices: (B, C, num_features, W)
    # gather along dim 2: gathered[b,c,i,j] = x[b,c,indices[b,c,i,j],j]
    # gathered shape: (B, C, num_features, W) = (B, C, 16, 32)
    # AdaptiveAvgPool2d((out_h, out_w)) on (B, C, 16, 32) -> (B, C, out_h, out_w)
    # pool_h = 16 // out_h, pool_w = 32 // out_w

    b = tl.program_id(0)
    c = tl.program_id(1)

    pool_h = num_features // out_h
    pool_w = width // out_w

    # Load the entire gathered plane into registers using 2D tiles
    # gathered[i, j] = x[b, c, indices[b,c,i,j], j] for i in [0,16), j in [0,32)
    # We'll compute the pool output directly.

    for oh in range(out_h):
        for ow in range(out_w):
            # Sum over the pool region: i in [oh*pool_h, (oh+1)*pool_h), j in [ow*pool_w, (ow+1)*pool_w)
            total = tl.zeros((pool_w,), dtype=tl.float32)
            for ph in range(pool_h):
                i = oh * pool_h + ph
                # Load indices for this row: idx[b, c, i, ow*pool_w : (ow+1)*pool_w]
                j_offsets = tl.arange(0, pool_w)
                idx_vals = tl.load(idx_ptr + (b * channels + c) * num_features * width
                                   + i * width + ow * pool_w + j_offsets)
                # Load x values: x[b, c, idx_vals, ow*pool_w + j_offsets]
                # x index: ((b*C + c) * H + idx_val) * W + (ow*pool_w + j_offset)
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

        grid = (B, C)
        _gather_pool_kernel[grid](
            x, indices, out,
            C, H, W,
            out_h, out_w,
            self.num_features,
            num_warps=1,
        )
        return out
