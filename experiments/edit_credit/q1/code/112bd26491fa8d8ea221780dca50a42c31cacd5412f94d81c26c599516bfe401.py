import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(x_ptr, out_ptr, in_channels, height, width,
                                  split_size, fill_value,
                                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements
    total = in_channels * height * width
    # each program handles a contiguous chunk, looping tiles
    num_progs = tl.num_programs(0)
    stride = tl.cdiv(total, num_progs)
    start = pid * stride
    end = tl.minimum(start + stride, total)
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # channel index for this element (dim=1 of the 4D tensor)
        # idx is linear over [in_channels, height, width]
        ch = idx // (height * width)
        # within-channel position
        pos_in_ch = idx % (height * width)
        # split into chunks of split_size along channel dim
        chunk_start = (ch // split_size) * split_size
        local_ch = ch - chunk_start
        # fill if element == 0 and local_ch is in a masked region? Reference:
        # split along dim=1 into chunks of split_size, then masked_fill(item==0, fill)
        # on EACH chunk. Since masked_fill applies to whole item regardless of
        # position, every zero in the tensor becomes fill_value.
        result = tl.where(val == 0, fill_value, val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        in_channels, height, width = x.shape[1], x.shape[2], x.shape[3]
        grid = (256,)
        _split_masked_fill_cat_kernel[grid](
            x, out, in_channels, height, width,
            self.split_size, self.fill_value,
            BLOCK=1024,
        )
        return out
