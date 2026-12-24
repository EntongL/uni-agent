import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(X, Out, B, C, HW, S, FillValue, BLOCK: tl.constexpr):
    # x has shape [B, C, HW] (H*W folded into one dim).
    # The reference does: split along the channel dim into C//S chunks,
    # apply masked_fill(chunk == 0, fill_value) to each chunk, then cat
    # the chunks back along the channel dim.  This kernel performs exactly
    # that: for each output chunk j it reads the matching input channel
    # range, applies the fill, and writes the chunk into the output at its
    # concatenated position.
    nch = C // S
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    total = num_progs * BLOCK
    start = pid * start
    # Iterate over output chunks (j) and within-chunk elements (e).
    # Linear output index = b*(C*HW) + (j*S + c_local)*HW + hw
    # We walk a global linear output index and map it back to (b, j, c_local, hw).
    total_elems = B * C * HW
    for off in range(start, min(start + total, total_elems), total):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        hw = idx % HW
        bc = idx // HW
        c = bc % C
        b = bc // C
        j = c // S
        c_local = c % S
        # source channel for this output position (split keeps channel order)
        src_c = j * S + c_local
        src_idx = (b * C + src_c) * HW + hw
        vals = tl.load(X + src_idx, mask=mask, other=0.0)
        result = tl.where(vals == 0, FillValue, vals)
        tl.store(Out + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        b, c, h, w = x.shape
        hw = h * w
        block = 1024
        grid = (256,)
        _split_masked_fill_cat_kernel[grid](x, out, b, c, hw, self.split_size, self.fill_value, BLOCK=block)
        return out
