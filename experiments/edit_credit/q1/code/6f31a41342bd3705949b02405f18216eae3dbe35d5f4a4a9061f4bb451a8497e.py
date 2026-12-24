import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_roll_kernel(x_ptr, out_ptr, height, width,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # x shape: (batch, 1, height, width)
    # out[i, 0, h, w] = ceil(x[i, 0, (h-1) % height, (w-2) % width])
    batch = tl.num_programs(0) // (height // BLOCK_H)
    pid = tl.program_id(0)
    bh = height // BLOCK_H
    bw = width // BLOCK_W
    b = pid // (bh * bw)
    rem = pid % (bh * bw)
    h0 = (rem // bw) * BLOCK_H
    w0 = (rem % bw) * BLOCK_W

    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)
    # source indices after roll shifts (1,2) on dims (2,3)
    src_h = (h_off - 1) % height
    src_w = (w_off - 2) % width
    src = tl.load(x_ptr + b * height * width
                  + src_h[:, None] * width + src_w[None, :])
    val = tl.ceil(src)
    tl.store(out_ptr + b * height * width
             + h_off[:, None] * width + w_off[None, :], val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        height, width = x.shape[2], x.shape[3]
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (x.shape[0] * (height // BLOCK_H) * (width // BLOCK_W),)
        _ceil_roll_kernel[grid](x, out, height, width,
                                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
