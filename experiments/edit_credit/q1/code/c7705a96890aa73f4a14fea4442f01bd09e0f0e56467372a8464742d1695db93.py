import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, FillValue, C, H, W, BLOCK: tl.constexpr):
    # X and Out have shape [N, C, H, W]; split/cat along C is a no-op,
    # so the result is just masked_fill over the whole tensor.
    pid = tl.program_id(0)
    total = C * H * W
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < total
    vals = tl.load(X + offs, mask=mask, other=0.0)
    out = tl.where(vals == 0, FillValue, vals)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n, c, h, w = x.shape
        total = c * h * w
        block = 1024
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, self.fill_value, c, h, w, BLOCK=block
        )
        return out
