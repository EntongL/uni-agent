import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    w_off = tl.program_id(1) * BLOCK
    w_mask = w_off + tl.arange(0, BLOCK) < width
    h_off = tl.arange(0, BLOCK)
    ptr = x_ptr + batch * height * width + h_off[:, None] * width + w_off + tl.arange(0, BLOCK)[None, :]
    mask = (h_off < height)[:, None] & w_mask[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    softplus = tl.log(1.0 + tl.exp(x))
    # m[h, w] = mish ; reduce over h (axis 0). Transpose so h is last dim.
    m = tl.trans(x * tl.math.tanh(softplus))  # (BLOCK_w, BLOCK_h)
    # now reduce over last axis (size BLOCK)
    a, b = tl.split(tl.reshape(m, (BLOCK, BLOCK // 2, 2)))
    m = a * b
    a, b = tl.split(tl.reshape(m, (BLOCK, BLOCK // 4, 2)))
    m = a * b
    a, b = tl.split(tl.reshape(m, (BLOCK, BLOCK // 8, 2)))
    m = a * b
    a, b = tl.split(tl.reshape(m, (BLOCK, BLOCK // 16, 2)))
    m = a * b
    a, b = tl.split(tl.reshape(m, (BLOCK, 1, 2)))
    m = a * b
    result = tl.reshape(m, (BLOCK,))
    tl.store(out_ptr + w_off + tl.arange(0, BLOCK), result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, _, height, width = x.shape
        out = torch.empty((batch, 1, width), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (batch, (width + BLOCK - 1) // BLOCK)
        _mish_prod_kernel[grid](x, out, height, width, BLOCK=BLOCK)
        return out
