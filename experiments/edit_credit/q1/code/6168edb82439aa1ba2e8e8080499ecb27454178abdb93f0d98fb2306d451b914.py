import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, split_size, fill_value,
                         batch_size, in_channels, height, width,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Total elements: batch * in_channels * height * width
    # We process along the last dim (width) which is contiguous.
    # Layout: [batch, in_channels, height, width]
    # The split is along dim=1 (in_channels), but the operation is
    # elementwise: replace 0 with fill_value. So we can just do it on
    # the whole tensor regardless of split boundaries.
    total = batch_size * in_channels * height * width
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    vals = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(vals == 0, tl.full([BLOCK], fill_value, dtype=vals.dtype), vals)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        total = batch_size * in_channels * height * width
        BLOCK = 1024
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, self.split_size, self.fill_value,
            batch_size, in_channels, height, width,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
