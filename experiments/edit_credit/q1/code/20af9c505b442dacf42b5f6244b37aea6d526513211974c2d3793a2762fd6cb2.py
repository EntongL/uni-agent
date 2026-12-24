import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x, indices, out, batch_size, channels, height, width,
                        num_features, pool_h, pool_w,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (batch, channel, pool_h_block, pool_w_block)
    b = tl.program_id(0)
    c = tl.program_id(1)
    ph = tl.program_id(2)
    pw = tl.program_id(3)

    # Pool output size is (pool_h, pool_w) = (4, 4)
    # Input height=32, width=32, so each pool cell covers 8x8 input pixels
    # But after gather on dim 2 (height), the height becomes num_features=16
    # So pool input is (batch, channels, num_features, width) = (128, 3, 16, 32)
    # Pool output is (4, 4), so each pool cell covers (16/4)=4 rows x (32/4)=8 cols

    # Gather: x_gathered[b, c, i, j] = x[b, c, indices[b, c, i, j], j]
    # where i is in [0, num_features), j is in [0, width)

    # For pool output (ph, pw), we average over:
    # rows: i in [ph * (num_features // pool_h), (ph+1) * (num_features // pool_h))
    # cols: j in [pw * (width // pool_w), (pw+1) * (width // pool_w))

    rows_per_pool = num_features // pool_h  # 16 // 4 = 4
    cols_per_pool = width // pool_w  # 32 // 4 = 8

    row_start = ph * rows_per_pool
    col_start = pw * cols_per_pool

    # Load the block of indices: (rows_per_pool, cols_per_pool)
    # indices shape: (batch, channels, num_features, width)
    idx_offsets_i = tl.arange(0, BLOCK_H)
    idx_offsets_j = tl.arange(0, BLOCK_W)

    # Load indices for this block
    idx = tl.load(indices + (b * channels + c) * num_features * width
                  + (row_start + idx_offsets_i)[:, None] * width
                  + (col_start + idx_offsets_j)[None, :],
                  mask=(idx_offsets_i < rows_per_pool)[:, None] & (idx_offsets_j < cols_per_pool)[None, :],
                  other=0)

    # Now gather: for each (i, j), value = x[b, c, idx[i,j], j]
    # x shape: (batch, channels, height, width)
    # x[b, c, idx, col_start + j]
    gathered = tl.load(x + (b * channels + c) * height * width
                       + idx * width
                       + (col_start + idx_offsets_j)[None, :],
                       mask=(idx_offsets_i < rows_per_pool)[:, None] & (idx_offsets_j < cols_per_pool)[None, :],
                       other=0.0)

    # Average over the block
    result = tl.sum(gathered) / (rows_per_pool * cols_per_pool)

    # Store to output
    out_idx = (b * channels + c) * pool_h * pool_w + ph * pool_w + pw
    tl.store(out + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        batch_size, channels, height, width = x.shape
        num_features = self.num_features
        pool_h, pool_w = self.pool_output_size

        out = torch.empty((batch_size, channels, pool_h, pool_w), device=x.device, dtype=x.dtype)

        rows_per_pool = num_features // pool_h
        cols_per_pool = width // pool_w

        BLOCK_H = tl.next_power_of_2(rows_per_pool)
        BLOCK_W = tl.next_power_of_2(cols_per_pool)

        grid = (batch_size, channels, pool_h, pool_w)

        _gather_pool_kernel[grid](
            x, indices, out,
            batch_size, channels, height, width,
            num_features, pool_h, pool_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
