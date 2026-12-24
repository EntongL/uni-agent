import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(X, Out, C, H, W, FillValue, BLOCK: tl.constexpr):
    # x has shape [B, C, H, W]; the operator is elementwise:
    #   out = where(x == 0, fill_value, x)
    # The split/masked_fill/cat in the reference is a no-op rearrangement,
    # so the full tensor is produced directly here.
    n = C * H * W
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    total = num_progs * BLOCK
    start = pid * BLOCK
    for off in range(start, min(start + total, n), total):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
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
        n = c * h * w
        block = 1024
        grid = (256,)
        _split_masked_fill_cat_kernel[grid](x, out, c, h, w, self.fill_value, BLOCK=block)
        return out
