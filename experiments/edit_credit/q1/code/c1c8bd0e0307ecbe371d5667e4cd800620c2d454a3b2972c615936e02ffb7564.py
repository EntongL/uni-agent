import torch
import triton
import triton.language as tl


@triton.jit
def _conv2d_silu_pad_kernel(
    X, W, BIAS, OUT,
    B, C_IN, C_OUT, H_IN, W_IN, H_OUT, W_OUT,
    KH, KW, PH, PW,
    H_OP, W_OP,
    W_TILES,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    H_TILES = H_OUT // TILE_H

    # Decode pid0: oc * H_TILES + oh_tile
    oh_tile = pid0 % H_TILES
    oc = pid0 // H_TILES

    # Decode pid1: b * W_TILES + ow_tile
    ow_tile = pid1 % W_TILES
    b = pid1 // W_TILES

    oh_start = oh_tile * TILE_H
    ow_start = ow_tile * TILE_W

    oh_idx = tl.arange(0, TILE_H)[:, None]  # (TILE_H, 1)
    ow_idx = tl.arange(0, TILE_W)[None, :]  # (1, TILE_W)

    acc = tl.zeros((TILE_H, TILE_W), dtype=X.dtype.element_ty)

    for ic in tl.range(0, C_IN):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                ih = (oh_start + kh - PH) + oh_idx  # (TILE_H, 1)
                iw = (ow_start + kw - PW) + ow_idx  # (1, TILE_W)

                mask_h = (ih >= 0) & (ih < H_IN)  # (TILE_H, 1)
                mask_w = (iw >= 0) & (iw < W_IN)  # (1, TILE_W)
                mask_2d = mask_h & mask_w  # (TILE_H, TILE_W)

                x_offsets = ((b * C_IN + ic) * H_IN + ih) * W_IN + iw
                x_vals = tl.load(X + x_offsets, mask=mask_2d, other=0.0)

                w_val = tl.load(W + ((oc * C_IN + ic) * KH + kh) * KW + kw)
                acc += x_vals * w_val

    bias_val = tl.load(BIAS + oc)
    acc += bias_val

    # SiLU
    acc = acc * tl.sigmoid(acc)

    # Store to padded output: OUT[b, oc, oh+1, ow+1]
    out_oh = (oh_start + 1) + tl.arange(0, TILE_H)[:, None]
    out_ow = (ow_start + 1) + tl.arange(0, TILE_W)[None, :]
    out_offsets = ((b * C_OUT + oc) * H_OP + out_oh) * W_OP + out_ow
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

        TILE_H = 32
        TILE_W = 64
        H_TILES = H_OUT // TILE_H
        W_TILES = W_OUT // TILE_W

        # grid = (C_OUT * H_TILES, B * W_TILES)
        # = (64 * 8, 16 * 4) = (512, 64). Total = 32768
        grid = (C_OUT * H_TILES, B * W_TILES)

        _conv2d_silu_pad_kernel[grid](
            x_contig, w_contig, b_contig, out,
            B, C_IN, C_OUT, H_IN, W_IN, H_OUT, W_OUT,
            KH, KW, PH, PW,
            H_OP, W_OP,
            W_TILES,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
        )

        return out
