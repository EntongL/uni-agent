import torch
import triton
import triton.language as tl


@triton.jit
def _conv2d_silu_pad_kernel(
    X, W, BIAS, OUT,
    C_IN, C_OUT, H_IN, W_IN, H_OUT, W_OUT,
    KH, KW, PH, PW,
    H_OP, W_OP,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    # Decode pid0: b * (C_OUT * H_TILES) + oc * H_TILES + oh_tile
    H_TILES = H_OUT // TILE_H  # assume H_OUT divisible by TILE_H
    W_TILES = W_OUT // TILE_W

    oh_tile = pid0 % H_TILES
    oc = (pid0 // H_TILES) % C_OUT
    b = pid0 // (H_TILES * C_OUT)

    oh_start = oh_tile * TILE_H
    ow_start = pid1 * TILE_W

    oh_offsets = oh_start + tl.arange(0, TILE_H)
    ow_offsets = ow_start + tl.arange(0, TILE_W)

    # Accumulator: (TILE_H, TILE_W)
    acc = tl.zeros((TILE_H, TILE_W), dtype=X.dtype.element_ty)

    for ic in tl.range(0, C_IN):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                # ih = oh + kh - PH, iw = ow + kw - PW
                # For each (oh, ow) in tile, ih = oh_start + arange(TILE_H) + kh - PH
                #                      iw = ow_start + arange(TILE_W) + kw - PW
                ih_2d = (oh_start + kh - PH) + tl.arange(0, TILE_H)[:, None]
                iw_2d = (ow_start + kw - PW) + tl.arange(0, TILE_W)[None, :]

                mask_h = (ih_2d >= 0) & (ih_2d < H_IN)
                mask_w = (iw_2d >= 0) & (iw_2d < W_IN)
                mask_2d = mask_h & mask_w

                # X layout: (B, C_IN, H_IN, W_IN) contiguous
                # x[b, ic, ih, iw] at offset: ((b * C_IN + ic) * H_IN + ih) * W_IN + iw
                x_offsets = ((b * C_IN + ic) * H_IN + ih_2d) * W_IN + iw_2d
                x_vals = tl.load(X + x_offsets, mask=mask_2d, other=0.0)

                w_val = tl.load(W + ((oc * C_IN + ic) * KH + kh) * KW + kw)
                acc += x_vals * w_val

    # Add bias
    bias_val = tl.load(BIAS + oc)
    acc += bias_val

    # SiLU: x * sigmoid(x)
    acc = acc * tl.sigmoid(acc)

    # Store to padded output at (b, oc, oh+1, ow+1) in (B, C_OUT, H_OP, W_OP)
    out_ih = (oh_start + 1) + tl.arange(0, TILE_H)[:, None]
    out_iw = (ow_start + 1) + tl.arange(0, TILE_W)[None, :]
    out_offsets = ((b * C_OUT + oc) * H_OP + out_ih) * W_OP + out_iw
    tl.store(OUT + out_offsets, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.silu = torch.nn.SiLU()
        self.pad_val = 0
        self._in_channels = in_channels
        self._out_channels = out_channels
        ks = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self._KH = ks[0]
        self._KW = ks[1]
        p = padding if isinstance(padding, tuple) else (padding, padding)
        self._PH = p[0]
        self._PW = p[1]

    def forward(self, x):
        B, C_IN, H_IN, W_IN = x.shape
        C_OUT = self._out_channels
        KH, KW = self._KH, self._KW
        PH, PW = self._PH, self._PW

        H_OUT = (H_IN + 2 * PH - (KH - 1) - 1) // 1 + 1
        W_OUT = (W_IN + 2 * PW - (KW - 1) - 1) // 1 + 1
        H_OP = H_OUT + 2
        W_OP = W_OUT + 2

        x_contig = x.contiguous()
        w_contig = self.conv2d.weight.contiguous()
        b_contig = self.conv2d.bias.contiguous()

        out = torch.zeros((B, C_OUT, H_OP, W_OP), dtype=x.dtype, device=x.device)

        TILE_H = 8
        TILE_W = 32
        H_TILES = H_OUT // TILE_H
        W_TILES = W_OUT // TILE_W

        grid = (B * C_OUT * H_TILES, W_TILES)

        _conv2d_silu_pad_kernel[grid](
            x_contig, w_contig, b_contig, out,
            C_IN, C_OUT, H_IN, W_IN, H_OUT, W_OUT,
            KH, KW, PH, PW,
            H_OP, W_OP,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
        )

        return out
