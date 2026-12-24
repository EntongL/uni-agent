import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    w_off = tl.program_id(1) * BLOCK_W
    w_idx = w_off + tl.arange(0, BLOCK_W)
    w_mask = w_idx < width
    # accumulate product over height rows
    acc = tl.full((BLOCK_W,), 1.0, dtype=x_ptr.dtype.element_ty)
    for h in range(0, height):
        ptr = x_ptr + batch * height * width + h * width + w_idx
        x = tl.load(ptr, mask=w_mask, other=0.0)
        softplus = tl.log(1.0 + tl.exp(x))
        mish = x * tl.math.tanh(softplus)
        acc = acc * mish
    tl.store(out_ptr + w_idx, acc, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, _, height, width = x.shape
        out = torch.empty((batch, 1, width), device=x.device, dtype=x.dtype)
        BLOCK_W = 32
        grid = (batch, (width + BLOCK_W - 1) // BLOCK_W)
        _mish_prod_kernel[grid](x, out, height, width, BLOCK_W=BLOCK_W)
        return out
