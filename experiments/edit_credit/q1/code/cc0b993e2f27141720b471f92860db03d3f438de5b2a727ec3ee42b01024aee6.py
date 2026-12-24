import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    batch_size, num_channels, spatial,
    k: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # Each program handles one (batch, channel) slice
    bc = tl.program_id(0)
    b = bc // num_channels
    c = bc % num_channels

    base = x_ptr + (b * num_channels + c) * spatial

    # Load the full channel row (spatial elements) in tiles
    # We need the top-k values; spatial is small (100), load all at once
    offs = tl.arange(0, BLOCK_S)
    mask = offs < spatial
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))

    # Find top-k by repeated max
    # k is small (3), do it iteratively
    result = tl.zeros([k], dtype=vals.dtype)
    work = vals
    for i in tl.range(0, k):
        m = tl.max(work)
        result = tl.where(tl.arange(0, k) == i, m, result)
        # zero out the max element(s) to find next
        work = tl.where(work == m, float('-inf'), work)

    # Hardswish: x * relu6(x + 3) / 6
    hs = result * tl.maximum(tl.minimum(result + 3, 6), 0) / 6

    out_offs = tl.arange(0, k)
    tl.store(out_ptr + (b * num_channels + c) * k + out_offs, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_channels, spatial = x.shape
        out = torch.empty((batch_size, num_channels, self.topk_k),
                          device=x.device, dtype=x.dtype)
        BLOCK_S = 128
        grid = (batch_size * num_channels,)
        _topk_gather_hardswish_kernel[grid](
            x, out, batch_size, num_channels, spatial,
            k=self.topk_k, BLOCK_S=BLOCK_S,
        )
        return out
