import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, indices_ptr, out_ptr,
                        C, H_in, W_in, Nf, W_out,
                        OH, OW,
                        BLOCK_W: tl.constexpr):
    # Each program handles one (batch, channel, out_h, out_w) block
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # Adaptive avg pool mapping: input height H_in -> output OH
    # For each output row oh, the input rows are [start_h, end_h)
    # start_h = oh * H_in // OH, end_h = (oh+1) * H_in // OH
    start_h = oh * H_in // OH
    end_h = (oh + 1) * H_in // OH

    # For each output col ow, input cols [start_w, end_w)
    start_w = ow * W_in // W_out
    end_w = (ow + 1) * W_in // W_out

    # Sum over the pool region
    # Pool region in gathered space: rows [start_h, end_h), cols [start_w, end_w)
    # But we need to gather first: gathered[b, c, i, j] = x[b, c, indices[b,c,i,j], j]
    # So gathered value at (i, j) = x[b, c, idx_i, j] where idx_i = indices[b,c,i,j]

    # Accumulate sum
    total = tl.zeros((1,), dtype=tl.float32)
    count = 0

    for i in range(start_h, end_h):
        # Load indices for this row: indices[b, c, i, start_w:end_w]
        # indices shape: (batch, channels, num_features, width)
        # indices[b, c, i, j] gives the row index in x to gather from
        w_offsets = tl.arange(0, BLOCK_W)
        w_mask = w_offsets < (end_w - start_w)
        # Load the width indices for this feature row i
        # indices[b, c, i, start_w + w_offsets]
        idx_vals = tl.load(indices_ptr + ((b * C + c) * Nf + i) * W_in + start_w + w_offsets,
                           mask=w_mask, other=0)
        # Now load x[b, c, idx_vals, start_w + w_offsets]
        # x shape: (batch, channels, height, width)
        # x[b, c, idx, j] is at x_ptr + ((b * C + c) * H_in + idx) * W_in + j
        x_vals = tl.load(x_ptr + ((b * C + c) * H_in + idx_vals) * W_in + start_w + w_offsets,
                         mask=w_mask, other=0.0)
        total += tl.sum(x_vals)
        count += (end_w - start_w)

    result = total / count
    # Store to out[b, c, oh, ow]
    # out shape: (batch, channels, OH, OW)
    tl.store(out_ptr + ((b * C + c) * OH + oh) * OW + ow, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        batch_size, channels, height, width = x.shape
        num_features = indices.shape[2]
        OH, OW = self.pool_output_size
        # After gather: (batch, channels, num_features, width)
        # Pool from (num_features, width) to (OH, OW)
        H_in = num_features
        W_in = width
        W_out = width  # pool output width = OW, but input width to pool = width

        # Actually: gather on dim 2 gives shape (batch, channels, num_features, width)
        # Then AdaptiveAvgPool2d(pool_output_size) pools (num_features, width) -> (OH, OW)
        # So H_in = num_features, W_in = width, OH = pool_output_size[0], OW = pool_output_size[1]

        out = torch.empty((batch_size, channels, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        grid = (batch_size, channels, OH, OW)

        _gather_pool_kernel[grid](
            x, indices, out,
            channels, height, width, num_features, W_out,
            OH, OW,
            BLOCK_W=BLOCK_W,
        )

        return out
