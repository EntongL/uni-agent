import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(x1_ptr, x2_ptr, out_ptr, B, C, H, W,
                    in_b_stride, in_c_stride, in_h_stride, in_w_stride,
                    out_b_stride, out_c_stride, out_h_stride, out_w_stride,
                    n_tile, BROW: tl.constexpr, BLOCK: tl.constexpr):
    # Persistent grid: loop over (c, h, w) tiles with tl.num_programs(0).
    # out[b, c, h, w] = GLU(x1[b, c, h, w]); out[b, c+C, h, w] = GLU(x2[...])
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

        d1 = tl.load(x1_ptr + in_off, mask=m2)
        g1 = tl.load(x1_ptr + in_goff, mask=m2)
        d2 = tl.load(x2_ptr + in_off, mask=m2)
        g2 = tl.load(x2_ptr + in_goff, mask=m2)

        y1 = d1 * tl.sigmoid(g1)
        y2 = d2 * tl.sigmoid(g2)

        out_off = bstride_o[:, None] + (c * out_c_stride + h * out_h_stride + w * out_w_stride)[None, :]
        tl.store(out_ptr + out_off, y1, mask=m2)
        out_off2 = bstride_o[:, None] + ((c + C) * out_c_stride + h * out_h_stride + w * out_w_stride)[None, :]
        tl.store(out_ptr + out_off2, y2, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        B, C2, H, W = x1.shape
        C = C2 // 2
        out = torch.empty((B, 2 * C, H, W), device=x1.device, dtype=x1.dtype)

        BLOCK = 64
        BROW = 16
        n_tile = C * H * W
        grid = (256,)

        _glu_cat_kernel[grid](
            x1, x2, out, B, C, H, W,
            x1.stride(0), x1.stride(1), x1.stride(2), x1.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            n_tile, BROW=BROW, BLOCK=BLOCK,
        )
        return out
