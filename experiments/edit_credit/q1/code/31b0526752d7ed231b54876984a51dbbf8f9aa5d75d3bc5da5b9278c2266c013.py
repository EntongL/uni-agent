import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                        channels, height, width, num_features,
                        oh, ow,
                        BLOCK_W: tl.constexpr):
    # each program handles one (batch, channel, out_h, out_w) tile
    b = tl.program_id(0)
    c = tl.program_id(1)
    ohi = tl.program_id(2)
    owi = tl.program_id(3)

    # input spatial dims for adaptive avg pool
    # output size (oh, ow), input (height, width)
    # for each output pixel, compute the input region
    # AdaptiveAvgPool2d: floor/ceil based boundaries
    # h_start = floor(ohi * height / oh), h_end = ceil((ohi+1) * height / oh)
    # w_start = floor(owi * width / ow), w_end = ceil((owi+1) * width / ow)
    h_start = (ohi * height) // oh
    h_end = ((ohi + 1) * height + oh - 1) // oh  # ceil
    w_start = (owi * width) // ow
    w_end = ((owi + 1) * width + ow - 1) // ow  # ceil

    # gather along dim 2 (height) using indices
    # indices shape: (batch, channels, num_features, width)
    # x shape: (batch, channels, height, width)
    # After gather: result[b, c, i, w] = x[b, c, indices[b, c, i, w], w]
    # So gathered[b, c, h, w] = x[b, c, indices[b, c, h, w], w]
    # But we only need h in [h_start, h_end) and w in [w_start, w_end)

    # Load the needed indices and gather
    # h range: h_start to h_end
    h_range = h_end - h_start
    w_range = w_end - w_start

    # We need to sum x[b, c, indices[b,c,h,w], w] for h in [h_start,h_end), w in [w_start,w_end)
    # Then divide by (h_range * w_range)

    total = tl.zeros((1,), dtype=tl.float32)

    # Loop over h in the range
    for h in range(h_start, h_end):
        # Load indices for this h: indices[b, c, h, w_start:w_end]
        w_offsets = tl.arange(0, BLOCK_W)
        w_mask = w_offsets < w_range
        idx = tl.load(idx_ptr + (b * channels + c) * num_features * width
                      + h * width + w_start + w_offsets, mask=w_mask, other=0)
        # Gather x[b, c, idx, w_start + w_offsets]
        # x is (batch, channels, height, width), so x[b, c, idx, w]
        # = x_ptr[(b * channels + c) * height * width + idx * width + w]
        vals = tl.load(x_ptr + (b * channels + c) * height * width
                       + idx * width + w_start + w_offsets, mask=w_mask, other=0.0)
        total += tl.sum(vals)

    result = total / (h_range * w_range)
    # Store to out[b, c, ohi, owi]
    # out shape: (batch, channels, oh, ow)
    tl.store(out_ptr + (b * channels + c) * oh * ow + ohi * ow + owi, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        batch_size, channels, height, width = x.shape
        oh, ow = self.pool_output_size

        out = torch.empty((batch_size, channels, oh, ow), device=x.device, dtype=torch.float32)

        BLOCK_W = 32
        grid = (batch_size, channels, oh, ow)

        _gather_pool_kernel[grid](
            x, indices, out,
            channels, height, width, self.num_features,
            oh, ow,
            BLOCK_W=BLOCK_W,
        )

        return out
