import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, block_hw: tl.constexpr):
    # x shape: (batch, 1, height, width)
    # out shape: (batch, 1, width)  -> prod over dim=2 (height)
    b = tl.program_id(0)
    # load the (height, width) tile for this batch
    hw_offsets = tl.arange(0, block_hw)
    # height * width elements; we process them in a 2D tile
    # Simpler: load full height x width as a 1D array of size height*width
    total = height * width
    # Use a 1D approach: load all elements, apply mish, then reduce product
    # But we need product over height dim for each width position.
    # Layout: x[b, 0, h, w] is at offset b*height*width + h*width + w
    # We want out[b, 0, w] = prod_h mish(x[b, 0, h, w])
    # Load as 2D: rows = height, cols = width
    h_offsets = tl.arange(0, block_hw)  # will use up to height
    w_offsets = tl.arange(0, block_hw)  # will use up to width
    # Mask for height and width
    h_mask = h_offsets < height
    w_mask = w_offsets < width
    # 2D index: h_offsets[:, None] * width + w_offsets[None, :]
    idx = h_offsets[:, None] * width + w_offsets[None, :]
    mask = h_mask[:, None] & w_mask[None, :]
    base = b * height * width
    x = tl.load(x_ptr + base + idx, mask=mask, other=1.0)
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    # softplus(x) = ln(1 + exp(x))
    # For numerical stability: softplus(x) = max(x,0) + ln(1 + exp(-|x|))
    softplus = tl.maximum(x, 0) + tl.log(1 + tl.exp(-tl.abs(x)))
    tanh_sp = tl.math.tanh(softplus)
    mish_x = x * tanh_sp
    # Product over height (axis 0), with mask: where mask is false, contribution is 1
    # mish_x already has 1.0 where masked (from load other=1.0), so product is fine
    result = tl.prod(mish_x, axis=0)
    # Store: out[b, 0, w] at offset b*width + w
    tl.store(out_ptr + b * width + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, 1, width), device=x.device, dtype=x.dtype)
        # block_hw must be >= max(height, width) and a power of 2
        block_hw = 32
        _mish_prod_kernel[(batch_size,)](
            x, out, height, width,
            block_hw=block_hw,
        )
        return out
