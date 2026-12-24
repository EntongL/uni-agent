import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, BLOCK_HW: tl.constexpr):
    batch = tl.program_id(0)
    # x shape: (batch, 1, height, width); reduce over dim=2 (height)
    w_off = tl.program_id(1) * BLOCK_HW
    w_mask = w_off + tl.arange(0, BLOCK_HW) < width
    h_off = tl.arange(0, BLOCK_HW)
    ptr = x_ptr + batch * height * width + h_off[:, None] * width + w_off + tl.arange(0, BLOCK_HW)[None, :]
    mask = (h_off < height)[:, None] & w_mask[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * tl.math.tanh(softplus)
    result = tl.prod(mish, axis=0)
    tl.store(out_ptr + w_off + tl.arange(0, BLOCK_HW), result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, _, height, width = x.shape
        out = torch.empty((batch, 1, width), device=x.device, dtype=x.dtype)
        BLOCK_HW = 32
        grid = (batch, tl.cdiv(width, BLOCK_HW))
        _mish_prod_kernel[grid](x, out, height, width, BLOCK_HW=BLOCK_HW)
        return out
