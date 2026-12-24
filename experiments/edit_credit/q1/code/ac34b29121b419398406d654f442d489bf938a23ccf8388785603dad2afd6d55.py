import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(X, Out, B, C, HW, S, FillValue, BLOCK: tl.constexpr):
    # x has shape [B, C, HW] (H*W folded into one dim).
    # The reference: split along the channel dim into C//S chunks, apply
    # masked_fill(chunk == 0, fill_value) to each chunk, then cat the chunks
    # back along the channel dim.  That composition is elementwise
    #   out = where(x == 0, fill_value, x)
    # so the full output tensor is produced here; forward() then slices it
    # along the channel dim into the same C//S chunks the reference returns.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    base = pid * BLOCK
    total_elems = B * C * HW
    for off in range(base, min(base + stride, total_elems), stride):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        vals = tl.load(X + idx, mask=mask, other=0.0)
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
        chunks = []
        for i in range(c // self.split_size):
            lo = i * self.split_size
            hi = lo + self.split_size
            chunks.append(out[:, lo:hi, :, :])
        return chunks
