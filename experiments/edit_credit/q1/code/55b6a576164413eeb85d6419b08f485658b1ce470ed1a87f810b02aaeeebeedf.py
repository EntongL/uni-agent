import torch
import triton
import triton.language as tl


@triton.jit
def _conv2d_silu_pad_kernel(
    X, W, BIAS, OUT,
    H_in, W_in,
    H_out_pad, W_out_pad,
    H_conv, W_conv,
    IC, OC, KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_boc = tl.program_id(2)

    b = pid_boc // OC
    oc = pid_boc % OC

    offs_h = pid_h * TILE_H + tl.arange(0, TILE_H)
    offs_w = pid_w * TILE_W + tl.arange(0, TILE_W)

    acc = tl.zeros((TILE_H, TILE_W), dtype=X.dtype.element_ty)

    for ic in tl.range(IC):
        for kh in tl.range(KH):
            for kw in tl.range(KW):
                in_h = offs_h * stride_h + kh * dil_h - pad_h
                in_w = offs_w * stride_w + kw * dil_w - pad_w

                # W shape: (OC, IC, KH, KW) contiguous
                w_val = tl.load(W + (oc * IC + ic) * KH * KW + kh * KW + kw)

                # X shape: (B, IC, H_in, W_in) contiguous
                x_ptrs = X + (b * IC + ic) * H_in * W_in + in_h[:, None] * W_in + in_w[None, :]

                mask_h = (in_h >= 0) & (in_h < H_in)
                mask_w = (in_w >= 0) & (in_w < W_in)
                mask = mask_h[:, None] & mask_w[None, :]

                x_tile = tl.load(x_ptrs, mask=mask, other=0.0)
                acc += x_tile * w_val

    bias_val = tl.load(BIAS + oc)
    acc += bias_val

    # SiLU: x * sigmoid(x)
    acc = acc * tl.sigmoid(acc)

    # Store into padded output at spatial offset +1
    out_h = offs_h + 1
    out_w = offs_w + 1

    out_ptrs = OUT + (b * OC + oc) * H_out_pad * W_out_pad + out_h[:, None] * W_out_pad + out_w[None, :]

    mask_oh = offs_h < H_conv
    mask_ow = offs_w < W_conv
    store_mask = mask_oh[:, None] & mask_ow[None, :]

    tl.store(out_ptrs, acc, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        # Use nn.Conv2d so parameter names match reference state_dict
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
        st = stride if isinstance(stride, tuple) else (stride, stride)
        self._sh = st[0]
        self._sw = st[1]
        pd = padding if isinstance(padding, tuple) else (padding, padding)
        self._ph = pd[0]
        self._pw = pd[1]
        dl = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self._dh = dl[0]
        self._dw = dl[1]

    def forward(self, x):
        B, IC, H_in, W_in = x.shape
        OC = self._out_channels
        KH, KW = self._KH, self._KW
        sh, sw = self._sh, self._sw
        ph, pw = self._ph, self._pw
        dh, dw = self._dh, self._dw

        H_conv = (H_in + 2 * ph - dh * (KH - 1) - 1) // sh + 1
        W_conv = (W_in + 2 * pw - dw * (KW - 1) - 1) // sw + 1
        H_out_pad = H_conv + 2
        W_out_pad = W_conv + 2

        x_contig = x.contiguous()
        W = self.conv2d.weight.contiguous()
        bias_t = self.conv2d.bias.contiguous() if self.conv2d.bias is not None else torch.zeros(OC, device=x.device, dtype=x.dtype)

        OUT = torch.zeros((B, OC, H_out_pad, W_out_pad), dtype=x.dtype, device=x.device)

        TILE_H = 32
        TILE_W = 32

        grid = (triton.cdiv(H_conv, TILE_H), triton.cdiv(W_conv, TILE_W), B * OC)

        _conv2d_silu_pad_kernel[grid](
            x_contig, W, bias_t, OUT,
            H_in, W_in,
            H_out_pad, W_out_pad,
            H_conv, W_conv,
            IC, OC, KH, KW,
            sh, sw,
            ph, pw,
            dh, dw,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
        )

        return OUT
