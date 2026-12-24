import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, block_w: tl.constexpr):
    # x shape: (batch, 1, height, width)
    # out shape: (batch, 1, width)  -> prod over dim=2 (height)
    b = tl.program_id(0)
    w_offsets = tl.arange(0, block_w)
    w_mask = w_offsets < width
    base = b * height * width
    # Accumulate product over height dimension
    # Initialize accumulator to 1.0 using tl.full
    acc = tl.full([block_w], 1.0, dtype=tl.float32)
    for h in range(0, height):
        idx = base + h * width + w_offsets
        x = tl.load(x_ptr + idx, mask=w_mask, other=1.0)
        # mish: x * tanh(softplus(x))
        softplus = tl.maximum(x, 0) + tl.log(1 + tl.exp(-tl.abs(x)))
        tanh_sp = tl.math.tanh(softplus)
        mish_x = x * tanh_sp
        acc = acc * mish_x
    tl.store(out_ptr + b * width + w_offsets, acc, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, 1, width), device=x.device, dtype=x.dtype)
        block_w = 32
        _mish_prod_kernel[(batch_size,)](
            x, out, height, width,
            block_w=block_w,
        )
        return out
