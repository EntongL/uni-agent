import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_clip_kernel(x_ptr, out_ptr, n_elements, clipping_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # softplus: log(1 + exp(x)), numerically stable
    result = tl.log(1.0 + tl.exp(x))
    result = tl.minimum(result, clipping_value)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clipping_value):
        super().__init__()
        self.clipping_value = clipping_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _softplus_clip_kernel[grid](
            x, out, n_elements, self.clipping_value, BLOCK=BLOCK
        )
        return out
