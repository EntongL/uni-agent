import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_silu_pad_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    N, C_in, C_out,
    H_in, W_in,
    H_out, W_out,
    H_pad, W_pad,
    KH, KW,
    SH, SW,
    PH, PW,
    DH, DW,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    oc = tl.program_id(2)

    oh_start = pid_h * BLOCK_H
    ow_start = pid_w * BLOCK_W

    oh_offsets = oh_start + tl.arange(0, BLOCK_H)
    ow_offsets = ow_start + tl.arange(0, BLOCK_W)

    mask_h = oh_offsets < H_out
    mask_w = ow_offsets < W_out
    mask_2d = mask_h[:, None] & mask_w[None, :]

    # Pre-load weight column for this oc: shape (C_in, KH, KW) -> flattened (C_in*KH*KW)
    # We'll loop over n, and for each n compute the conv tile

    for n in tl.range(0, N):
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X_ptr.dtype.element_ty)

        for ic in tl.range(0, C_in):
            for kh in tl.range(0, KH):
                for kw in tl.range(0, KW):
                    w_idx = (oc * C_in + ic) * KH * KW + kh * KW + kw
                    w_val = tl.load(W_ptr + w_idx)

                    ih = oh_offsets * SH - PH + kh * DH
                    iw = ow_offsets * SW - PW + kw * DW

                    ih_valid = (ih >= 0) & (ih < H_in)
                    iw_valid = (iw >= 0) & (iw < W_in)

                    x_base = X_ptr + n * C_in * H_in * W_in + ic * H_in * W_in
                    x_ptrs = x_base + ih[:, None] * W_in + iw[None, :]
                    x_mask = (ih_valid[:, None] & iw_valid[None, :]) & mask_2d
                    x_vals = tl.load(x_ptrs, mask=x_mask, other=0.0)

                    acc += w_val * x_vals

        if HAS_BIAS:
            b_val = tl.load(B_ptr + oc)
            acc += b_val

        # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
        acc = acc / (1.0 + tl.exp(-acc))

        # Store to padded output (interior at offset 1,1)
        poh = oh_offsets + 1
        pow_ = ow_offsets + 1

        out_base = OUT_ptr + n * C_out * H_pad * W_pad + oc * H_pad * W_pad
        out_ptrs = out_base + poh[:, None] * W_pad + pow_[None, :]
        tl.store(out_ptrs, acc, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.has_bias = bias

        # Use nn.Conv2d for parameter initialization compatibility
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, self.kernel_size,
            stride=self.stride, padding=self.padding,
            dilation=self.dilation, bias=bias
        )
        self.pad_val = 0

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        KH, KW = self.kernel_size
        SH, SW = self.stride
        PH, PW = self.padding
        DH, DW = self.dilation

        H_out = (H_in + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        W_out = (W_in + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        H_pad = H_out + 2
        W_pad = W_out + 2

        x = x.contiguous()
        w = self.conv2d.weight.contiguous()
        b = self.conv2d.bias.contiguous() if self.has_bias else w[:0]

        out = torch.zeros(N, C_out, H_pad, W_pad, dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16

        # Grid: (cdiv(H_out, BLOCK_H), cdiv(W_out, BLOCK_W), C_out)
        # Total programs: 16 * 16 * 64 = 16384 < 65535
        grid = (
            triton.cdiv(H_out, BLOCK_H),
            triton.cdiv(W_out, BLOCK_W),
            C_out,
        )

        _conv2d_silu_pad_kernel[grid](
            x, w, b, out,
            N, C_in, C_out,
            H_in, W_in,
            H_out, W_out,
            H_pad, W_pad,
            KH, KW,
            SH, SW,
            PH, PW,
            DH, DW,
            HAS_BIAS=self.has_bias,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )

        return out
