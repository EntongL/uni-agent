import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_scatter_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, Cin, Cout, H, W, KH, KW, OH, OW,
    stride, padding,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Scatter formulation: for each input pixel (iy, ix), add x[iy,ix]*w[ky,kx] to y[oy,ox]
    # where oy = iy*stride - padding + ky, ox = ix*stride - padding + kx
    oc = tl.program_id(0)
    iy_block = tl.program_id(1)
    ix_block = tl.program_id(2)

    iy = iy_block * BLOCK_H + tl.arange(0, BLOCK_H)
    ix = ix_block * BLOCK_W + tl.arange(0, BLOCK_W)
    iy_mask = iy < H
    ix_mask = ix < W
    in_mask = iy_mask[:, None] & ix_mask[None, :]

    for n in range(0, N):
        for ci in range(0, Cin):
            x_val = tl.load(
                x_ptr + ((n * Cin + ci) * H + iy[:, None]) * W + ix[None, :],
                mask=in_mask, other=0.0,
            )

            for ky in range(0, KH):
                for kx in range(0, KW):
                    oy = iy * stride - padding + ky
                    ox = ix * stride - padding + kx
                    valid_oy = (oy >= 0) & (oy < OH)
                    valid_ox = (ox >= 0) & (ox < OW)
                    valid = valid_oy[:, None] & valid_ox[None, :] & in_mask

                    w_val = tl.load(w_ptr + (ci * Cout + oc) * KH * KW + ky * KW + kx)

                    tl.atomic_add(
                        y_ptr + ((n * Cout + oc) * OH + oy[:, None]) * OW + ox[None, :],
                        x_val * w_val,
                        mask=valid,
                    )


@triton.jit
def _add_bias_relu_maxpool_kernel(
    y_ptr, b_ptr, o_ptr,
    N, Cout, OH, OW,
    BLOCK_PY: tl.constexpr,
):
    c = tl.program_id(0)
    py_block = tl.program_id(1)
    px = tl.program_id(2)

    py = py_block * BLOCK_PY + tl.arange(0, BLOCK_PY)
    py_mask = py < (OH // 2)

    row0 = 2 * py
    row1 = 2 * py + 1
    col0 = 2 * px
    col1 = 2 * px + 1

    bias = tl.load(b_ptr + c)

    for n in range(0, N):
        base = (n * Cout + c) * OH * OW
        v00 = tl.load(y_ptr + base + row0 * OW + col0, mask=py_mask, other=-float('inf')) + bias
        v01 = tl.load(y_ptr + base + row0 * OW + col1, mask=py_mask, other=-float('inf')) + bias
        v10 = tl.load(y_ptr + base + row1 * OW + col0, mask=py_mask, other=-float('inf')) + bias
        v11 = tl.load(y_ptr + base + row1 * OW + col1, mask=py_mask, other=-float('inf')) + bias

        m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
        m = tl.maximum(m, 0.0)

        tl.store(
            o_ptr + (n * Cout + c) * (OH // 2) * (OW // 2) + py * (OW // 2) + px,
            m,
            mask=py_mask,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        x = x.contiguous()
        N, Cin, H, W = x.shape
        Cout = self.out_channels
        KH = KW = self.kernel_size
        stride = self.stride
        padding = self.padding

        OH = (H - 1) * stride - 2 * padding + self.output_padding + KH
        OW = (W - 1) * stride - 2 * padding + self.output_padding + KW

        y = torch.zeros((N, Cout, OH, OW), device=x.device, dtype=x.dtype)
        out = torch.empty((N, Cout, OH // 2, OW // 2), device=x.device, dtype=x.dtype)

        w = self.deconv.weight
        b = self.deconv.bias

        BLOCK_H = 8
        BLOCK_W = 8
        grid1 = (Cout, (H + BLOCK_H - 1) // BLOCK_H, (W + BLOCK_W - 1) // BLOCK_W)
        _conv_transpose_scatter_kernel[grid1](
            x, w, b, y,
            N, Cin, Cout, H, W, KH, KW, OH, OW,
            stride, padding,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )

        BLOCK_PY = 8
        grid2 = (Cout, (OH // 2 + BLOCK_PY - 1) // BLOCK_PY, OW // 2)
        _add_bias_relu_maxpool_kernel[grid2](
            y, b, out,
            N, Cout, OH, OW,
            BLOCK_PY=BLOCK_PY,
        )
        return out
