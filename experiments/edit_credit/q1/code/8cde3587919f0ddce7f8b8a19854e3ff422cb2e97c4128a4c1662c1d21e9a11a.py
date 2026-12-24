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
    tl.store(out_ptr + row, res.to(out_ptr.dtype.element_ty))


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
        flat = torch.empty((n * hw,), dtype=x.dtype, device=x.device)
        grid = (n,)
        _sum_leaky_relu_kernel[grid](x, flat, hw, BLOCK=1024)
        return flat[::hw].view(n, 1, 1, 1)
