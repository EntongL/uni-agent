import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, width, height, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width * height
    total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for off in range(0, width * height, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < width * height
        total += tl.load(base + idx, mask=mask, other=0.0)
    s = tl.sum(total)
    result = tl.where(s > 0, s, 0.01 * s)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        width = shape[-1]
        height = shape[-2]
        outer = x.numel() // (width * height)
        out = torch.empty((outer, 1), dtype=x.dtype, device=x.device)
        _sum_leaky_relu_kernel[(outer,)](x, out, width, height, BLOCK=1024)
        return out.view(x.shape[0], 1, 1, 1)
