import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad2d_kernel(
    x_ptr,          # input tensor (N, C, H, W)
    out_ptr,        # output tensor (N, C, H+2*ph, W+2*pw)
    N, C, H, W,
    pH, pW,         # padded H, W
    ph, pw,         # pad_height, pad_width
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    ph_block = tl.program_id(2)
    pw_block = tl.program_id(3)

    oh0 = ph_block * BLOCK_H
    ow0 = pw_block * BLOCK_W

    oh_off = oh0 + tl.arange(0, BLOCK_H)
    ow_off = ow0 + tl.arange(0, BLOCK_W)

    # source coords
    sh = oh_off - ph
    sw = ow_off - pw

    in_h = (sh >= 0) & (sh < H)
    in_w = (sw >= 0) & (sw < W)
    valid = in_h & in_w

    base = ((n * C + c) * H) * W
    # input element pointer offset for (sh, sw)
    src_off = base + sh[:, None] * W + sw[None, :]

    x_base = x_ptr + ((n * C + c) * H) * W
    val = tl.load(x_base + sh[:, None] * W + sw[None, :], mask=valid, other=0.0)

    out_base = out_ptr + ((n * C + c) * pH) * pW
    tl.store(out_base + oh_off[:, None] * pW + ow_off[None, :], val,
             mask=(oh_off[:, None] < pH) & (ow_off[None, :] < pW))


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height

    def forward(self, x):
        N, C, H, W = x.shape
        ph = self.pad_height
        pw = self.pad_width
        pH = H + 2 * ph
        pW = W + 2 * pw
        out = torch.empty((N, C, pH, pW), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N, C, triton.cdiv(pH, BLOCK_H), triton.cdiv(pW, BLOCK_W))
        _zero_pad2d_kernel[grid](
            x, out, N, C, H, W, pH, pW, ph, pw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
