import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    H_out, W_out,
    pad_w, pad_h,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * H_out * W_out
    mask = offs < total

    # decompose flat index into (n, c, h_out, w_out)
    w_out = offs % W_out
    tmp = offs // W_out
    h_out = tmp % H_out
    tmp = tmp // H_out
    c = tmp % C
    n = tmp // C

    # source coords
    h_in = h_out - pad_h
    w_in = w_out - pad_w

    in_mask = mask & (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)

    # source flat index
    src = ((n * C + c) * H + h_in) * W + w_in
    val = tl.load(x_ptr + src, mask=in_mask, other=0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height

    def forward(self, x):
        N, C, H, W = x.shape
        pad_w = self.pad_width
        pad_h = self.pad_height
        H_out = H + 2 * pad_h
        W_out = W + 2 * pad_w
        out = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)
        total = N * C * H_out * W_out
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _zero_pad2d_kernel[grid](
            x, out,
            N, C, H, W,
            H_out, W_out,
            pad_w, pad_h,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
