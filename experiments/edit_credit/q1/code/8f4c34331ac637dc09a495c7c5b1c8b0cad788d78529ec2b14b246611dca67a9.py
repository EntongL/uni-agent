import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_elu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # hardshrink with lambd=0.5: zero out |x| <= 0.5
    hs = tl.where(tl.abs(x) > 0.5, x, 0.0)
    # elu: x if x > 0 else expm1(x)
    result = tl.where(hs > 0, hs, tl.exp(hs) - 1)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _hardshrink_elu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
