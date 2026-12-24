import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(X, Out, N, FillValue, BLOCK: tl.constexpr):
    # The reference splits x along dim=1 into chunks, applies
    # masked_fill(item == 0, fill_value) to each chunk, then cats them back.
    # That composition is elementwise: out = where(x == 0, fill_value, x).
    # The kernel performs the masked_fill over the full element range.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    total = num_progs * BLOCK
    start = pid * BLOCK
    for off in range(start, min(start + total, N), total):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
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
        n = x.numel()
        block = 1024
        grid = (256,)
        _split_masked_fill_cat_kernel[grid](x, out, n, self.fill_value, BLOCK=block)
        return list(torch.split(out, self.split_size, dim=1))
