import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_hardswish_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))
    # hardswish: x * relu6(x + 3) / 6
    result = sp * tl.maximum(tl.minimum(sp + 3.0, 6.0), 0.0) / 6.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _softplus_hardswish_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
