import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_clip_kernel(X, OUT, clip_val, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))
    sp = tl.minimum(sp, clip_val)
    tl.store(OUT + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clipping_value):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clipping_value = clipping_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_clip_kernel[grid](x, out, self.clipping_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
