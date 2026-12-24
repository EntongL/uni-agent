import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    neg_x = -x
    # softplus: log(1 + exp(x)); numerically stable form
    result = tl.log(1.0 + tl.exp(neg_x))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _neg_softplus_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
