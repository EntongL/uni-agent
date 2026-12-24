import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Transposed-convolution kernel ---------------------------------------
# ConvTranspose2d: y[oy] = sum_{iy, ky} x[iy] * w[ky]  where oy = iy*s - p + ky
# For a given oy, valid iy satisfy: ky = oy - iy*s + p in [0, KH)
#   => (oy + p) / s - KH < iy <= (oy + p) / s
#   => iy ranges over at most ceil(KH / s) consecutive values.
#
# We loop over dy in [0, MAX_IY) where iy = iy_base + dy,
#   iy_base = floor((oy + p) / s) - (KH - 1) // s  (lowest possible iy)
# Actually simpler: iy_base = (oy + p) // s, and we check iy_base, iy_base-1, ...
#
# For stride=2, KH=3: at most 2 iy values per oy.
# General: loop dy from 0 to (KH + stride - 2) // stride - 1
#   iy_candidate = (oy + p) // stride - dy
#   ky = oy - iy_candidate * stride + p
#   valid if 0 <= iy_candidate < H and 0 <= ky < KH

@triton.jit
def _conv_transpose_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, Cin, Cout, H, W, KH, KW, OH, OW,
    stride, padding,
    BLOCK_Y: tl.constexpr,
    MAX_DY: tl.constexpr,
):
    oc = tl.program_id(0)
    oy_block = tl.program_id(1)
    ox = tl.program_id(2)

    oy = oy_block * BLOCK_Y + tl.arange(0, BLOCK_Y)
    oy_mask = oy < OH

    bias = tl.load(b_ptr + oc)

    for n in range(0, N):
        acc = tl.zeros([BLOCK_Y], dtype=x_ptr.dtype.element_ty)
        for ci in range(0, Cin):
            for dy in tl.range(0, MAX_DY):
                iy = (oy + padding) // stride - dy
                ky = oy - iy * stride + padding
                y_valid = (iy >= 0) & (iy < H) & (ky >= 0) & (ky < KH) & oy_mask

                for dx in tl.range(0, MAX_DY):
                    ix = (ox + padding) // stride - dx
                    kx = ox - ix * stride + padding
                    x_valid = (ix >= 0) & (ix < W) & (kx >= 0) & (kx < KW)
                    valid = y_valid & x_valid

                    x_val = tl.load(
                        x_ptr + ((n * Cin + ci) * H + iy) * W + ix,
                        mask=valid, other=0.0,
                    )
                    w_val = tl.load(
                        w_ptr + ((ci * Cout + oc) * KH + ky) * KW + kx,
                        mask=valid, other=0.0,
                    )
                    acc += x_val * w_val
        acc += bias
        tl.store(
            y_ptr + ((n * Cout + oc) * OH + oy) * OW + ox,
            acc,
            mask=oy_mask,
        )


# ---- ReLU + MaxPool2d(2,2) fused kernel ----------------------------------
@triton.jit
def _relu_maxpool_kernel(
    y_ptr, o_ptr,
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

    for n in range(0, N):
        base = (n * Cout + c) * OH * OW
        v00 = tl.load(y_ptr + base + row0 * OW + col0, mask=py_mask, other=-float('inf'))
        v01 = tl.load(y_ptr + base + row0 * OW + col1, mask=py_mask, other=-float('inf'))
        v10 = tl.load(y_ptr + base + row1 * OW + col0, mask=py_mask, other=-float('inf'))
        v11 = tl.load(y_ptr + base + row1 * OW + col1, mask=py_mask, other=-float('inf'))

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

        y = torch.empty((N, Cout, OH, OW), device=x.device, dtype=x.dtype)
        out = torch.empty((N, Cout, OH // 2, OW // 2), device=x.device, dtype=x.dtype)

        w = self.deconv.weight
        b = self.deconv.bias

        # max number of iy (or ix) candidates per output pixel
        MAX_DY = (KH + stride - 1) // stride + 1

        BLOCK_Y = 8
        grid1 = (Cout, (OH + BLOCK_Y - 1) // BLOCK_Y, OW)
        _conv_transpose_kernel[grid1](
            x, w, b, y,
            N, Cin, Cout, H, W, KH, KW, OH, OW,
            stride, padding,
            BLOCK_Y=BLOCK_Y,
            MAX_DY=MAX_DY,
        )

        BLOCK_PY = 8
        grid2 = (Cout, (OH // 2 + BLOCK_PY - 1) // BLOCK_PY, OW // 2)
        _relu_maxpool_kernel[grid2](
            y, out,
            N, Cout, OH, OW,
            BLOCK_PY=BLOCK_PY,
        )
        return out
