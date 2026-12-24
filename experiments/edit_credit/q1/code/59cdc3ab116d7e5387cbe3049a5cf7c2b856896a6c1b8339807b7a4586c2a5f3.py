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
                                H_BLOCK: tl.constexpr, W_BLOCK: tl.constexpr,
                                C_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * (num_classes * height * width)
    max_val = float("-inf")
    max_c = 0
    for c in range(num_classes):
        cbase = base + c * (height * width)
        ch = 0
        while ch < height:
            offs_h = ch + tl.arange(0, H_BLOCK)
            offs_w = tl.arange(0, W_BLOCK)
            offs = offs_h[:, None] * width + offs_w[None, :]
            mask = offs_h[:, None] < height
            v = tl.load(cbase + offs, mask=mask, other=float("-inf"))
            v = tl.math.tanh(v)
            cmax = tl.max(v)
            if cmax > max_val:
                max_val = cmax
                max_c = c
            ch += H_BLOCK
    outbase = out_ptr + row * num_classes
    offs_c = tl.arange(0, C_BLOCK)
    res = (offs_c == max_c).to(out_ptr.dtype.element_ty)
    tl.store(outbase + offs_c, res, mask=offs_c < num_classes)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size, num_classes, height, width = x.shape
        out = torch.empty((batch_size, num_classes), dtype=torch.int64, device=x.device)
        H_BLOCK = 16
        W_BLOCK = _npow2(width)
        C_BLOCK = _npow2(num_classes)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            H_BLOCK=H_BLOCK, W_BLOCK=W_BLOCK, C_BLOCK=C_BLOCK,
        )
        return out
