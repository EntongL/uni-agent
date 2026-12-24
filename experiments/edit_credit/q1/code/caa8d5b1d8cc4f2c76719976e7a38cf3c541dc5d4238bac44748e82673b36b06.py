import torch
import triton
import triton.language as tl


@triton.jit
def _conv2d_silu_kernel(
    X, W, BIAS, OUT,
    B_size, C_in, C_out, H_in, W_in, H_out, W_out,
    KH: tl.constexpr, KW: tl.constexpr,
    pad_h: tl.constexpr, pad_w: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    b_idx = pid_bc // C_out
    oc = pid_bc % C_out

    oh0 = pid_h * BLOCK_H
    ow0 = pid_w * BLOCK_W

    oh_off = oh0 + tl.arange(0, BLOCK_H)
    ow_off = ow0 + tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)
    bias_val = tl.load(BIAS + oc)
    acc += bias_val

    w_base = W + oc * C_in * KH * KW
    for ic in tl.range(0, C_in):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                w_val = tl.load(w_base + ic * KH * KW + kh * KW + kw)
                ih = oh_off + (kh - pad_h)
                iw = ow_off + (kw - pad_w)
                mask_h = (ih >= 0) & (ih < H_in)
                mask_w = (iw >= 0) & (iw < W_in)
                mask2d = mask_h[:, None] & mask_w[None, :]
                x_ptrs = X + b_idx * C_in * H_in * W_in + ic * H_in * W_in + ih[:, None] * W_in + iw[None, :]
                x_vals = tl.load(x_ptrs, mask=mask2d, other=0.0)
                acc += x_vals * w_val

    # SiLU: x * sigmoid(x)
    acc = acc * tl.sigmoid(acc)

    # Store into padded output interior: OUT[b, oc, 1+oh, 1+ow]
    # OUT shape: (B, C_out, H_out+2, W_out+2)
    HP2 = H_out + 2
    WP2 = W_out + 2
    out_h = oh_off + 1
    out_w = ow_off + 1
    out_ptrs = OUT + (b_idx * C_out + oc) * HP2 * WP2 + out_h[:, None] * WP2 + out_w[None, :]
    tl.store(out_ptrs, acc)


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
        self._ph = p[0]
        self._pw = p[1]
        s = stride if isinstance(stride, tuple) else (stride, stride)
        self._sh = s[0]
        self._sw = s[1]
        d = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self._dh = d[0]
        self._dw = d[1]

    def forward(self, x):
        B, C_in, H_in, W_in = x.shape
        C_out = self._out_channels
        KH, KW = self._KH, self._KW
        ph, pw = self._ph, self._pw
        sh, sw = self._sh, self._sw
        dh, dw = self._dh, self._dw

        H_out = (H_in + 2 * ph - dh * (KH - 1) - 1) // sh + 1
        W_out = (W_in + 2 * pw - dw * (KW - 1) - 1) // sw + 1

        x = x.contiguous()
        weight = self.conv2d.weight  # (C_out, C_in, KH, KW)
        bias = self.conv2d.bias if self.conv2d.bias is not None else torch.zeros(C_out, device=x.device, dtype=x.dtype)

        # Padded output, zeros
        HP2 = H_out + 2
        WP2 = W_out + 2
        out = torch.zeros(B, C_out, HP2, WP2, dtype=x.dtype, device=x.device)

        BLOCK_H = 32
        BLOCK_W = 32
        grid_h = triton.cdiv(H_out, BLOCK_H)
        grid_w = triton.cdiv(W_out, BLOCK_W)
        grid_bc = B * C_out

        _conv2d_silu_kernel[(grid_h, grid_w, grid_bc)](
            x, weight, bias, out,
            B, C_in, C_out, H_in, W_in, H_out, W_out,
            KH=KH, KW=KW,
            pad_h=ph, pad_w=pw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
