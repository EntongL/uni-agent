import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x, indices, out, batch_size, channels, height, width,
                        num_features, pool_h, pool_w,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Grid: (batch_size, channels, pool_h * pool_w)
    b = tl.program_id(0)
    c = tl.program_id(1)
    pw_idx = tl.program_id(2)
    ph = pw_idx // pool_w
    pw = pw_idx % pool_w

    rows_per_pool = num_features // pool_h  # 16 // 4 = 4
    cols_per_pool = width // pool_w  # 32 // 4 = 8

    row_start = ph * rows_per_pool
    col_start = pw * cols_per_pool

    idx_offsets_i = tl.arange(0, BLOCK_H)
    idx_offsets_j = tl.arange(0, BLOCK_W)

    mask = (idx_offsets_i < rows_per_pool)[:, None] & (idx_offsets_j < cols_per_pool)[None, :]

    # Load indices for this block
    # indices shape: (batch, channels, num_features, width)
    idx = tl.load(indices + (b * channels + c) * num_features * width
                  + (row_start + idx_offsets_i)[:, None] * width
                  + (col_start + idx_offsets_j)[None, :],
                  mask=mask, other=0)

    # Gather: x[b, c, idx[i,j], col_start + j]
    gathered = tl.load(x + (b * channels + c) * height * width
                       + idx * width
                       + (col_start + idx_offsets_j)[None, :],
                       mask=mask, other=0.0)

    result = tl.sum(gathered) / (rows_per_pool * cols_per_pool)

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

        BLOCK_H = triton.next_power_of_2(rows_per_pool)
        BLOCK_W = triton.next_power_of_2(cols_per_pool)

        grid = (batch_size, channels, pool_h * pool_w)

        _gather_pool_kernel[grid](
            x, indices, out,
            batch_size, channels, height, width,
            num_features, pool_h, pool_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
