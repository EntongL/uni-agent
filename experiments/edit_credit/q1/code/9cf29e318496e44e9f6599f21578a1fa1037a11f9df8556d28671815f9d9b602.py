import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    divisor, channels, in_channels, h, w,
    BLOCK: tl.constexpr,
):
    n_elem = in_channels * h * w
    # Each program handles a contiguous tile of the output along the
    # flattened (channel, h, w) space, starting at channel 0.
    # Output layout: [batch, channels, h, w]
    #   channels 0..in_channels-1   : x / divisor
    #   channels in_channels..2*in_channels-1 : tensor1 (broadcast over h,w)
    #   channels 2*in_channels..channels-1    : tensor2 (broadcast over h,w)

    pid = tl.program_id(0)
    # total output elements per batch
    total_per_batch = channels * h * w
    tile = BLOCK
    # number of tiles along the flattened output
    num_tiles = (total_per_batch + tile - 1) // tile

    for t in range(pid, num_tiles, tl.num_programs(0)):
        start = t * tile
        end = start + tile
        # global flattened index within one batch
        idx = tl.arange(0, BLOCK) + start
        mask = idx < total_per_batch
        # decompose idx into (ch, hw)
        ch = idx // (h * w)
        hw = idx % (h * w)
        # value
        val = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        # region 0: x / divisor
        m0 = (ch < in_channels) & mask
        x_val = tl.load(x_ptr + idx, mask=m0, other=0.0)
        val += tl.where(m0, x_val / divisor, 0.0)
        # region 1: tensor1
        m1 = (ch >= in_channels) & (ch < 2 * in_channels) & mask
        t1_val = tl.load(t1_ptr + (ch - in_channels), mask=m1, other=0.0)
        val += tl.where(m1, t1_val, 0.0)
        # region 2: tensor2
        m2 = (ch >= 2 * in_channels) & mask
        t2_val = tl.load(t2_ptr + (ch - 2 * in_channels), mask=m2, other=0.0)
        val += tl.where(m2, t2_val, 0.0)
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, in_channels, h, w = x.shape
        out = torch.empty((batch, self.channels, h, w), device=x.device, dtype=x.dtype)
        # process each batch element
        BLOCK = 4096
        total_per_batch = self.channels * h * w
        num_tiles = (total_per_batch + BLOCK - 1) // BLOCK
        grid = (min(num_tiles, 256),)
        for b in range(batch):
            _div_cat_kernel[grid](
                x[b], self.tensor1, self.tensor2, out[b],
                self.divisor, self.channels, in_channels, h, w,
                BLOCK=BLOCK,
            )
        return out
