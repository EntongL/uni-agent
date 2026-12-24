import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(
    x_ptr,
    out_ptr,
    fill_value,
    n,
    BLOCK: tl.constexpr,
):
    # The reference splits along dim=1 into chunks of split_size, applies
    # masked_fill(item == 0, fill_value) to each chunk, then concatenates the
    # chunks back along dim=1 in the same order. Concatenating the same chunks
    # in the same order reproduces the original layout, so the result equals an
    # elementwise masked_fill over the whole tensor.
    for start in range(0, n, BLOCK):
        offs = start + tl.program_id(0) * BLOCK
        mask = offs < n
        v = tl.load(x_ptr + offs, mask=mask)
        result = tl.where(v == 0, tl.full([1], fill_value, dtype=v.dtype), v)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (min((n + BLOCK - 1) // BLOCK, 65535),)
        _split_masked_fill_cat_kernel[grid](
            x,
            out,
            self.fill_value,
            n,
            BLOCK=BLOCK,
        )
        return out
