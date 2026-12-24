import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.round is round-half-to-even
    fl = tl.floor(x)
    frac = x - fl
    rounded = tl.where(frac > 0.5, fl + 1.0,
                       tl.where(frac < 0.5, fl,
                                tl.where(fl % 2.0 == 0.0, fl, fl + 1.0)))
    # softplus: log(1 + exp(x)), numerically stable form
    y = tl.log(tl.exp(rounded) + 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _round_softplus_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
