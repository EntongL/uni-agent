import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ctv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, H_in, W_in, H_out, W_out,
    KH, KW, S, P,
    BLOCK_CO: tl.constexpr, BLOCK_OH: tl.constexpr, BLOCK_OW: tl.constexpr,
):
    co_tile = tl.program_id(1)
    bh_tile = tl.program_id(2)

    h_per_b = H_out // BLOCK_OH
    b_off = bh_tile // h_per_b
    oh_tile = bh_tile % h_per_b

    co = co_tile * BLOCK_CO + tl.arange(0, BLOCK_CO)
    co_m = co[None, :]
    co_c = co[:, None]
    co_valid = co_tile * BLOCK_CO + BLOCK_CO <= C_out

    oh = oh_tile * BLOCK_OH + tl.arange(0, BLOCK_OH)
    ow = tl.arange(0, BLOCK_OW)
    oh_m = oh[:, None]
    ow_m = ow[None, :]

    acc = tl.zeros((BLOCK_OH, BLOCK_OW, BLOCK_CO), dtype=x_ptr.dtype.element_ty)

    for ci in tl.range(0, C_in):
        for dkh in tl.range(0, KH):
            sh = oh + (P - dkh)
            src_h = sh // S
            rem_h = sh - src_h * S
            valid_h = (sh >= 0) & (sh < H_in * S) & (rem_h == 0)
            for dkv in tl.range(0, KW):
                sw = ow + (P - dkv)
                src_w = sw // S
                rem_w = sw - src_w * S
                valid_w = (sw >= 0) & (sw < W_in * S) & (rem_w == 0)

                x_mask = (src_h[:, None] < H_in) & (src_w[None, :] < W_in)
                xval = tl.load(
                    x_ptr + b_off * C_in * H_in * W_in
                    + ci * H_in * W_in
                    + src_h[:, None] * W_in
                    + src_w[None, :],
                    mask=x_mask, other=0.0,
                )

                wval = tl.load(
                    w_ptr + ci * C_out * KH * KW
                    + co_c * KH * KW
                    + dkh * KW
                    + dkv,
                    mask=co_valid, other=0.0,
                )

                valid = (valid_h[:, None] & valid_w[None, :])[:, :, None]
                prod = (xval[:, :, None] * wval[None, None, :]).to(x_ptr.dtype.element_ty)
                acc += tl.where(valid, prod, 0.0)

    bias = tl.load(b_ptr + co, mask=co_valid, other=0.0)
    acc += bias[None, None, :]

    out_base = b_off * C_out * H_out * W_out + co_m * H_out * W_out
    out_mask = (oh_m < H_out) & (ow_m < W_out) & co_valid[None, None, :]
    tl.store(
        out_ptr + out_base + oh_m * W_out + ow_m,
        -acc,
        mask=out_mask,
    )


def _ctv2d(x, w, b, C_in, C_out, KH, KW, S, P):
    B, _, H_in, W_in = x.shape
    H_out = (H_in - 1) * S - 2 * P + KH
    W_out = (W_in - 1) * S - 2 * P + KW
    out = torch.empty((B, C_out, H_out, W_out), device=x.device, dtype=x.dtype)
    BLOCK_OW = max(16, triton.next_power_of_2(W_out))
    BLOCK_OH = 1
    BLOCK_CO = 16
    grid = (B, C_out // BLOCK_CO, B * (H_out // BLOCK_OH))
    _ctv2d_kernel[grid](
        x, w, b, out,
        B, C_in, C_out, H_in, W_in, H_out, W_out,
        KH, KW, S, P,
        BLOCK_CO, BLOCK_OH, BLOCK_OW,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_flag = bias
        w = torch.empty((in_channels, out_channels, kernel_size, kernel_size), dtype=torch.float32)
        nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        self.register_buffer("w_buf", w)
        if bias:
            self.register_buffer("bias_buf", torch.empty(out_channels, dtype=torch.float32))
            nn.init.constant_(self.bias_buf, 0.0)
        else:
            self.register_buffer("bias_buf", torch.zeros(out_channels, dtype=torch.float32))

    def forward(self, x):
        return _ctv2d(
            x, self.w_buf, self.bias_buf,
            self.in_channels, self.out_channels,
            self.kernel_size, self.kernel_size,
            self.stride, self.padding,
        )
