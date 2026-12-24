import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, HW, BLOCK: tl.constexpr):
    # Single program: sum the whole (flattened) input, apply leaky_relu,
    # then broadcast the scalar to every output position.
    acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        val = tl.load(x_ptr + idx, mask=idx < HW, other=0.0)
        acc += val
    s = tl.sum(acc)
    res = tl.where(s > 0, s, s * 0.01)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        tl.store(out_ptr + idx, res, mask=idx < HW)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        grid = (1,)
        _sum_leaky_relu_kernel[grid](x, out, total, BLOCK=1024)
        return out
