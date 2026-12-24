import torch
import torch.nn as nn
import triton
import triton.language as tl


def _npow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr,
                                num_classes, height, width,
                                C_BLOCK: tl.constexpr, P_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * (num_classes * height * width)
    outbase = out_ptr + row * (num_classes * height * width)
    r = 0
    while r < height * width:
        max_val = float("-inf")
        max_c = 0
        for c in range(num_classes):
            cbase = base + c * (height * width) + r
            v = tl.load(cbase)
            v = tl.math.tanh(v)
            if v > max_val:
                max_val = v
                max_c = c
        ob = outbase + r
        offs = tl.arange(0, C_BLOCK)
        res = (offs == max_c).to(out_ptr.dtype.element_ty)
        tl.store(ob + offs, res, mask=offs < num_classes)
        po = tl.arange(0, P_BLOCK)
        tl.store(ob + max_c * (height * width) + po,
                 tl.full((P_BLOCK,), 1, out_ptr.dtype.element_ty),
                 mask=po < height * width)
        r += 1


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size, num_classes, height, width = x.shape
        out = torch.zeros((batch_size, num_classes * height * width),
                          dtype=torch.int64, device=x.device)
        C_BLOCK = _npow2(num_classes)
        P_BLOCK = _npow2(height * width)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            C_BLOCK=C_BLOCK, P_BLOCK=P_BLOCK,
        )
        return out
