import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    batch_size, num_channels, topk_k, spatial_size,
    BLOCK_CHANNELS: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // spatial_size
    spatial = pid % spatial_size

    channel_offsets = tl.arange(0, BLOCK_CHANNELS)
    channel_mask = channel_offsets < num_channels
    # x is (batch, channels, H, W), contiguous
    # x[b, c, s] = x_ptr[b * num_channels * spatial_size + c * spatial_size + s]
    vals = tl.load(
        x_ptr + batch * num_channels * spatial_size
        + channel_offsets * spatial_size + spatial,
        mask=channel_mask,
        other=float('-inf'),
    )

    for k in range(topk_k):
        max_val = tl.max(vals)
        # Hardswish: x * relu6(x + 3) / 6
        hs = max_val * tl.maximum(tl.minimum(max_val + 3.0, 6.0), 0.0) / 6.0
        # out is (batch, topk_k, H, W), contiguous
        # out[b, k, s] = out_ptr[b * topk_k * spatial_size + k * spatial_size + s]
        tl.store(
            out_ptr + batch * topk_k * spatial_size
            + k * spatial_size + spatial,
            hs,
        )
        vals = tl.where(vals == max_val, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        batch_size, num_channels, H, W = x.shape
        spatial_size = H * W
        out = torch.empty(
            (batch_size, self.topk_k, H, W), device=x.device, dtype=x.dtype
        )
        grid = (batch_size * spatial_size,)
        _topk_gather_hardswish_kernel[grid](
            x, out,
            batch_size, num_channels, self.topk_k, spatial_size,
            BLOCK_CHANNELS=64,
        )
        return out
