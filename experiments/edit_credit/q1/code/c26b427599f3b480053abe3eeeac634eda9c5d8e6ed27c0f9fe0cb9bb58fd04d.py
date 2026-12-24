import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad_kernel(x_ptr, y_ptr,
                     B, C, H, W,
                     p, yC, yH, yW,
                     n_interior, n_total,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK
    z = tl.zeros((BLOCK,), dtype=y_ptr.dtype.element_ty)

    # Phase 1: zero-fill the entire padded output.
    for _ in range(0, n_total, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_total
        tl.store(y_ptr + offs, z, mask=mask)

    # Phase 2: write relu(x) into the interior of the padded output.
    for _ in range(0, n_interior, nprog * BLOCK):
        lin = base + tl.arange(0, BLOCK)
        mask = lin < n_interior
        w = lin % W
        h = (lin // W) % H
        c = (lin // (W * H)) % C
        b = lin // (W * H * C)
        x = tl.load(x_ptr + lin, mask=mask, other=0.0)
        y = tl.maximum(x, 0.0)
        yoff = (b * yC + c) * (yH * yW) + (h + p) * yW + (w + p)
        tl.store(y_ptr + yoff, y, mask=mask)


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

        _relu_pad_kernel[grid](x, y, B, C, H, W, p, yC, yH, yW,
                               n_interior, n_total, BLOCK=BLOCK)
        return y
