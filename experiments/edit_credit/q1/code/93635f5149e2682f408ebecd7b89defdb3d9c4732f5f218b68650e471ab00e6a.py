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
    po = tl.arange(0, P_BLOCK)
    pmask = po < height * width
    offs_c = tl.arange(0, C_BLOCK)
    cmask = offs_c < num_classes
    for r in range(0, height * width):
        ptrs = base + offs_c[:, None] * (height * width) + r
        mask = cmask[:, None] & pmask[None, :]
        v = tl.load(ptrs, mask=mask, other=float("-inf"))
        v = tl.math.tanh(v)
        amax = tl.max(v, axis=0)
        amax_c = tl.argmax(v, axis=0)
        res = (offs_c == amax_c).to(out_ptr.dtype.element_ty)
        tl.store(outbase + r * num_classes + offs_c, res, mask=cmask)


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
