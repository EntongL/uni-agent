import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(X, Out, height, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * height * width
    offs = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
    for h in range(0, height):
        ptr = base + h * width + offs
        mask = offs < width
        total += tl.load(ptr, mask=mask, other=0.0)
    total = tl.sum(total)
    result = tl.where(total > 0, total, total * 0.01)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x: (batch, 1, height, width)
        batch = shape[0]
        height = shape[2]
        width = shape[3]
        out = torch.empty((batch, 1, 1, 1), device=x.device, dtype=x.dtype)
        BLOCK = max(16, triton.next_power_of_2(width))
        _sum_leaky_relu_kernel[(batch,)](
            x, out, height, width, BLOCK=BLOCK
        )
        return out
