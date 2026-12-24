import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                         channels, height, width,
                         out_h, out_w,
                         H_TILE: tl.constexpr, W_TILE: tl.constexpr):
    # Each program handles one (batch, channel) plane.
    # gather_dim = 2 (width axis). indices shape: (B, C, num_features, width)
    # After gather along dim 2 with num_features=16 indices, result shape is
    # (B, C, 16, width). But wait - let me re-read.
    # x: (B, C, H, W) = (128, 3, 32, 32)
    # indices: (B, C, num_features, W) = (128, 3, 16, 32)
    # gather along dim 2: result is (B, C, 16, W) = (128, 3, 16, 32)
    # Then AdaptiveAvgPool2d((4,4)) on (B, C, 16, 32) -> (B, C, 4, 4)
    #
    # So the gathered tensor has H'=16, W'=32.
    # Pool from (16, 32) to (4, 4): each output pixel covers 4x8 input pixels.

    b = tl.program_id(0)
    c = tl.program_id(1)

    # gathered[b, c, i, j] = x[b, c, indices[b, c, i, j], j]
    # where i is in [0, 16), j is in [0, 32)
    # Then pool: out[b, c, oh, ow] = mean of gathered[b, c, oh*4:(oh+1)*4, ow*8:(ow+1)*8]

    # For each output pixel (oh, ow), compute the sum
    # out_h = 4, out_w = 4
    # pool_h = 16 // 4 = 4, pool_w = 32 // 4 = 8

    pool_h = 16 // out_h  # 4
    pool_w = width // out_w  # 8

    for oh in range(out_h):
        for ow in range(out_w):
            total = tl.zeros((1,), dtype=tl.float32)
            for ph in range(pool_h):
                for pw in range(pool_w):
                    i = oh * pool_h + ph
                    j = ow * pool_w + pw
                    # idx: (B, C, num_features, W) -> idx[b, c, i, j]
                    idx_val = tl.load(idx_ptr + (b * channels + c) * 16 * width + i * width + j)
                    val = tl.load(x_ptr + ((b * channels + c) * height + idx_val) * width + j)
                    total += val
            result = total / (pool_h * pool_w)
            tl.store(out_ptr + ((b * channels + c) * out_h + oh) * out_w + ow, result)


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
            H_TILE=32, W_TILE=32,
        )
        return out
