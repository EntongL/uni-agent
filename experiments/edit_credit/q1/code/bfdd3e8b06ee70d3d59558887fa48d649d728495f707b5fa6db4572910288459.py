import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softplus_hardswish_kernel(X, Out, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_ELEMENTS
    x = tl.load(X + offs, mask=mask)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # hardswish: x * relu6(x + 3) / 6
    hw = sp * tl.minimum(tl.maximum(sp + 3.0, 0.0), 6.0) / 6.0
    tl.store(Out + offs, hw, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        softplus_hardswish_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
