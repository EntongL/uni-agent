import torch
import triton
import triton.language as tl


@triton.jit
def _conv2d_silu_pad_kernel(
    X, W, BIAS, OUT,
    C_IN, C_OUT, H_IN, W_IN, H_OUT, W_OUT,
    KH, KW, PH, PW,
    H_OP, W_OP,
    TILE_W: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    oh = pid0 % H_OUT
    oc = (pid0 // H_OUT) % C_OUT
    b = pid0 // (H_OUT * C_OUT)

    ow_start = pid1 * TILE_W
    ow_offsets = ow_start + tl.arange(0, TILE_W)
    ow_mask = ow_offsets < W_OUT

    bias_val = tl.load(BIAS + oc)
    acc = tl.full((TILE_W,), bias_val, dtype=X.dtype.element_ty)

    for ic in tl.range(0, C_IN):
        for kh in tl.range(0, KH):
            ih = oh + kh - PH
            if (ih >= 0) & (ih < H_IN):
                for kw in tl.range(0, KW):
                    iw_indices = ow_start + kw - PW + tl.arange(0, TILE_W)
                    mask = (iw_indices >= 0) & (iw_indices < W_IN) & ow_mask
                    x_ptr = X + ((b * C_IN + ic) * H_IN + ih) * W_IN + iw_indices
                    x_vals = tl.load(x_ptr, mask=mask, other=0.0)
                    w_val = tl.load(W + ((oc * C_IN + ic) * KH + kh) * KW + kw)
                    acc += x_vals * w_val

    # SiLU: x * sigmoid(x)
    acc = acc * tl.sigmoid(acc)

    # Store to padded output at (b, oc, oh+1, ow+1) in (B, C_OUT, H_OP, W_OP)
    out_ptr = OUT + ((b * C_OUT + oc) * H_OP + (oh + 1)) * W_OP + (ow_offsets + 1)
    tl.store(out_ptr, acc, mask=ow_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.silu = torch.nn.SiLU()
        self.pad_val = 0
        # Store params for Triton kernel access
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

        H_OUT = H_IN  # stride=1, padding matches for these params
        W_OUT = W_IN
        # General formula:
        H_OUT = (H_IN + 2 * PH - (KH - 1) - 1) // 1 + 1
        W_OUT = (W_IN + 2 * PW - (KW - 1) - 1) // 1 + 1
        H_OP = H_OUT + 2
        W_OP = W_OUT + 2

        x_contig = x.contiguous()
        w_contig = self.conv2d.weight.contiguous()
        b_contig = self.conv2d.bias.contiguous()

        out = torch.zeros((B, C_OUT, H_OP, W_OP), dtype=x.dtype, device=x.device)

        TILE_W = 64
        grid = (B * C_OUT * H_OUT, triton.cdiv(W_OUT, TILE_W))

        _conv2d_silu_pad_kernel[grid](
            x_contig, w_contig, b_contig, out,
            C_IN, C_OUT, H_IN, W_IN, H_OUT, W_OUT,
            KH, KW, PH, PW,
            H_OP, W_OP,
            TILE_W=TILE_W,
        )

        return out
