import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_add_kernel(
    x_ptr, mean_ptr, out_ptr,
    batch, height, width, channels, mean_dim,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    # base offset for this (batch, height) row: [batch, channels, height, width]
    row_start = (b * channels + 0) * height * width + h * width
    if mean_dim == 1:
        # flatten -> [batch, channels*height*width]; mean over dim=1
        # => average over the channels*height*width block for this batch
        total = channels * height * width
        acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        count = 0
        for i in range(0, total, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            mask = offs < total
            vals = tl.load(x_ptr + b * total + offs, mask=mask, other=0.0)
            acc += vals
            count += tl.sum(mask.to(vals.dtype))
        result = tl.sum(acc) / count
    else:
        # generic fallback: mean over width (dim=3) for this (batch, height)
        offs = tl.arange(0, BLOCK)
        mask = offs < width
        vals = tl.load(x_ptr + row_start + offs, mask=mask, other=0.0)
        result = tl.sum(vals) / tl.sum(mask.to(vals.dtype))
    mean_val = tl.load(mean_ptr)
    tl.store(out_ptr + b, result + mean_val)


def _flatten_mean_add(x, mean, mean_dim):
    batch, channels, height, width = x.shape
    out = torch.empty((batch,), device=x.device, dtype=x.dtype)
    if mean_dim == 1:
        grid = (batch,)
    else:
        grid = (batch, height)
    _flatten_mean_add_kernel[grid](
        x, mean, out,
        batch, height, width, channels, mean_dim,
        BLOCK=1024,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        return _flatten_mean_add(x, self.mean, self.mean_dim)
