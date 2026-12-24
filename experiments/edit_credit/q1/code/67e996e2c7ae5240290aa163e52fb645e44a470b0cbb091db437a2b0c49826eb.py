import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, B, C, H, W,
                in_b_stride, in_c_stride, in_h_stride, in_w_stride,
                out_b_stride, out_c_stride, out_h_stride, out_w_stride,
                n_tile, BROW: tl.constexpr, BLOCK: tl.constexpr):
    # Elementwise GLU over a single [B, 2C, H, W] tensor.
    # out[b, c, h, w] = x[b, c, h, w] * sigmoid(x[b, c+C, h, w])
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for offset in range(pid * BLOCK, n_tile, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_tile

        w = idx % W
        rem = idx // W
        h = rem % H
        c = rem // H

        b = tl.arange(0, BROW)
        bmask = b < B
        bstride = b * in_b_stride
        bstride_o = b * out_b_stride
        m2 = bmask[:, None] & mask[None, :]

        in_off = bstride[:, None] + (c * in_c_stride + h * in_h_stride + w * in_w_stride)[None, :]
        in_goff = bstride[:, None] + ((c + C) * in_c_stride + h * in_h_stride + w * in_w_stride)[None, :]

        d = tl.load(x_ptr + in_off, mask=m2)
        g = tl.load(x_ptr + in_goff, mask=m2)

        y = d * tl.sigmoid(g)

        out_off = bstride_o[:, None] + (c * out_c_stride + h * out_h_stride + w * out_w_stride)[None, :]
        tl.store(out_ptr + out_off, y, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        B, C2, H, W = x1.shape
        C = C2 // 2

        out1 = torch.empty((B, C, H, W), device=x1.device, dtype=x1.dtype)
        out2 = torch.empty((B, C, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 64
        BROW = 16
        n_tile = C * H * W
        grid = (256,)

        _glu_kernel[grid](
            x1, out1, B, C, H, W,
            x1.stride(0), x1.stride(1), x1.stride(2), x1.stride(3),
            out1.stride(0), out1.stride(1), out1.stride(2), out1.stride(3),
            n_tile, BROW=BROW, BLOCK=BLOCK,
        )
        _glu_kernel[grid](
            x2, out2, B, C, H, W,
            x2.stride(0), x2.stride(1), x2.stride(2), x2.stride(3),
            out2.stride(0), out2.stride(1), out2.stride(2), out2.stride(3),
            n_tile, BROW=BROW, BLOCK=BLOCK,
        )
        return torch.cat((out1, out2), dim=1)
