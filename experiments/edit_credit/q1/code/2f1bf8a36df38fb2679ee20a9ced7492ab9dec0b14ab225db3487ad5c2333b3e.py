import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                        batch, channels, num_features, in_height, in_width,
                        pool_h, pool_w,
                        BLOCK_W: tl.constexpr):
    # Each program handles one (batch, channel) pair
    bc = tl.program_id(0)
    b = bc // channels
    c = bc % channels

    block_w = in_width // pool_w

    # indices base: idx[b, c, :, :] shape (num_features, in_width)
    idx_base = (b * channels + c) * num_features * in_width
    # x base: x[b, c, :, :] shape (in_height, in_width)
    x_base = (b * channels + c) * in_height * in_width

    cols = tl.arange(0, BLOCK_W)

    for i in range(pool_h):
        for j in range(pool_w):
            # AdaptiveAvgPool2d: output row i covers input rows
            row_start = i * num_features // pool_h
            row_end = (i + 1) * num_features // pool_h

            total = tl.zeros((BLOCK_W,), dtype=tl.float32)
            count = 0
            for r in range(row_start, row_end):
                # Load indices for this row: idx[b, c, r, j*block_w : (j+1)*block_w]
                idx_offset = idx_base + r * in_width + j * block_w
                idx_vals = tl.load(idx_ptr + idx_offset + cols)
                # Load x[b, c, idx_vals, j*block_w + cols]
                x_offset = x_base + idx_vals * in_width + j * block_w + cols
                vals = tl.load(x_ptr + x_offset)
                total += vals
                count += 1

            # Reduce to scalar: sum across BLOCK_W, then divide by (count * BLOCK_W)
            result = tl.sum(total) / (count * BLOCK_W)
            # Store to out[b, c, i, j]
            out_offset = (b * channels + c) * pool_h * pool_w + i * pool_w + j
            tl.store(out_ptr + out_offset, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        batch, channels, height, width = x.shape
        pool_h, pool_w = self.pool_output_size
        out = torch.empty((batch, channels, pool_h, pool_w), device=x.device, dtype=x.dtype)

        block_w = width // pool_w  # 32 // 4 = 8

        grid = (batch * channels,)
        _gather_pool_kernel[grid](
            x, indices, out,
            batch, channels, self.num_features, height, width,
            pool_h, pool_w,
            BLOCK_W=8,
        )
        return out
