import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    batch_size, num_channels, h, w,
    k: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (batch, h, w) position
    # x shape: (batch, num_channels, h, w)
    # topk along dim=1 (num_channels)
    bw = tl.program_id(0)
    spatial_total = h * w
    b = bw // spatial_total
    hw = bw % spatial_total

    # Load all channel values for this (b, h, w) position
    # x[b, c, h, w] is at offset b*num_channels*h*w + c*h*w + hw
    offs = tl.arange(0, BLOCK_C)
    mask = offs < num_channels
    vals = tl.load(x_ptr + b * num_channels * h * w + offs * h * w + hw,
                   mask=mask, other=float('-inf'))

    # Find top-k values by repeated max
    result = tl.zeros([k], dtype=vals.dtype)
    work = vals
    for i in tl.range(0, k):
        m = tl.max(work)
        result = tl.where(tl.arange(0, k) == i, m, result)
        work = tl.where(work == m, float('-inf'), work)

    # Hardswish: x * relu6(x + 3) / 6
    hs = result * tl.maximum(tl.minimum(result + 3, 6), 0) / 6

    # out shape: (batch, k, h, w)
    # out[b, i, h, w] is at offset b*k*h*w + i*h*w + hw
    out_offs = tl.arange(0, k)
    tl.store(out_ptr + b * k * h * w + out_offs * h * w + hw, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_channels, h, w = x.shape
        out = torch.empty((batch_size, self.topk_k, h, w),
                          device=x.device, dtype=x.dtype)
        BLOCK_C = 128
        grid = (batch_size * h * w,)
        _topk_gather_hardswish_kernel[grid](
            x, out, batch_size, num_channels, h, w,
            k=self.topk_k, BLOCK_C=BLOCK_C,
        )
        return out
