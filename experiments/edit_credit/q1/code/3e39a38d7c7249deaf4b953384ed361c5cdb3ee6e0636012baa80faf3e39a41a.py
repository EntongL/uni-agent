import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, HW, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * HW
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        val = tl.load(base + idx, mask=idx < HW, other=0.0)
        acc += val
    s = tl.sum(acc)
    res = tl.where(s > 0, s, s * 0.01)
    out_base = out_ptr + row * HW
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        tl.store(out_base + idx, res.to(out_ptr.dtype.element_ty), mask=idx < HW)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n = shape[0]
        hw = 1
        for d in shape[1:]:
            hw *= d
        out = torch.empty((n * hw,), dtype=x.dtype, device=x.device)
        grid = (n,)
        _sum_leaky_relu_kernel[grid](x, out, hw, BLOCK=1024)
        return out
