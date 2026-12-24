import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_relu6_kernel(X, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        # relu: max(x, 0)
        y = tl.maximum(x, tl.zeros_like(x))
        # relu6: clamp(y, 0, 6)
        y = tl.minimum(y, tl.full_like(y, 6.0))
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_relu6_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
