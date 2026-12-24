import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _attn_kernel(X, OUT, scaling,
                 D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(X + row * D + offs, mask=mask, other=0.0)
    s = tl.sum(x * x)
    out = (s * scaling) / D
    tl.store(OUT + row * D + offs, tl.full([BLOCK], out, dtype=OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty_like(x)
        _attn_kernel[(B,)](x, out, float(self.scaling_factor), D, triton.next_power_of_2(D))
        return out
