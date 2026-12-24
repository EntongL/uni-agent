import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(x_ptr, y_ptr,
                     B, C, H, W,
                     yC, yH, yW,
                     n_elements,
                     BLOCK: tl.constexpr):
    # 4D interior index space (B, C, H, W) mapped into padded output.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK
    for _ in range(0, n_elements, nprog * BLOCK):
        lin = base + tl.arange(0, BLOCK)
        mask = lin < n_elements
        w = lin % W
        h = (lin // W) % H
        c = (lin // (W * H)) % C
        b = lin // (W * H * C)
        x = tl.load(x_ptr + lin, mask=mask, other=0.0)
        y = tl.maximum(x, 0.0)
        yoff = b * (yC * yH * yW) + c * (yH * yW) + h * yW + w
        tl.store(y_ptr + yoff, y, mask=mask)


@triton.jit
def _zero_kernel(y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK
    z = tl.zeros((BLOCK,), dtype=y_ptr.dtype.element_ty)
    for _ in range(0, n_elements, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        tl.store(y_ptr + offs, z, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        p = self.padding_size
        B, C, H, W = x.shape
        yC, yH, yW = C + 2 * p, H + 2 * p, W + 2 * p
        y = torch.empty(B, yC, yH, yW, dtype=x.dtype, device=x.device)

        n_interior = B * C * H * W
        n_total = y.numel()
        BLOCK = 1024
        grid = (256,)

        _zero_kernel[grid](y, n_total, BLOCK=BLOCK)
        _relu_pad_kernel[grid](x, y, B, C, H, W, yC, yH, yW,
                               n_interior, BLOCK=BLOCK)
        return y
