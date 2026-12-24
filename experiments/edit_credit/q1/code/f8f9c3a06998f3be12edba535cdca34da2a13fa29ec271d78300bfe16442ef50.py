import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                        channels, height, width, num_features,
                        oh, ow,
                        BLOCK_W: tl.constexpr):
    # grid: (batch_size, channels, oh * ow)
    b = tl.program_id(0)
    c = tl.program_id(1)
    ow_flat = tl.program_id(2)
    ohi = ow_flat // ow
    owi = ow_flat % ow

    # AdaptiveAvgPool2d boundaries
    h_start = (ohi * height) // oh
    h_end = ((ohi + 1) * height + oh - 1) // oh
    w_start = (owi * width) // ow
    w_end = ((owi + 1) * width + ow - 1) // ow

    h_range = h_end - h_start
    w_range = w_end - w_start

    total = tl.zeros((1,), dtype=tl.float32)

    for h in range(h_start, h_end):
        w_offsets = tl.arange(0, BLOCK_W)
        w_mask = w_offsets < w_range
        idx = tl.load(idx_ptr + (b * channels + c) * num_features * width
                      + h * width + w_start + w_offsets, mask=w_mask, other=0)
        vals = tl.load(x_ptr + (b * channels + c) * height * width
                       + idx * width + w_start + w_offsets, mask=w_mask, other=0.0)
        total += tl.sum(vals)

    result = total / (h_range * w_range)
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
        grid = (batch_size, channels, oh * ow)

        _gather_pool_kernel[grid](
            x, indices, out,
            channels, height, width, self.num_features,
            oh, ow,
            BLOCK_W=BLOCK_W,
        )

        return out
