import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_neg_kernel(
    x_ptr,          # [N, C_in, H_in, W_in]
    w_ptr,          # [C_out, C_in, KH, KW]
    b_ptr,          # [C_out]
    out_ptr,        # [N, C_out, H_out, W_out]
    N, C_in, C_out,
    H_in, W_in,
    KH, KW,
    H_out, W_out,
    S, P,
    OUT_W,  # = W_out
    OUT_R,  # = H_out * W_out
    X_NCH,  # = C_in * H_in * W_in (per-n stride)
    OUT_NCH,  # = C_out * H_out * W_out (per-n stride)
    BLK_OUT: tl.constexpr,
    C_IN: tl.constexpr,
    KH_: tl.constexpr,
    KW_: tl.constexpr,
):
    pid = tl.program_id(0)
    num_row_tiles = tl.cdiv(OUT_R, BLK_OUT)
    c_out = pid // num_row_tiles
    tile_id = pid % num_row_tiles

    offs_r = tile_id * BLK_OUT + tl.arange(0, BLK_OUT)
    r_mask = offs_r < OUT_R
    oh = offs_r // OUT_W
    ow = offs_r % OUT_W

    bias_val = tl.load(b_ptr + c_out)

    for n in tl.range(0, N):
        acc = tl.zeros((BLK_OUT,), dtype=x_ptr.dtype.element_ty)
        for c_in in tl.range(0, C_IN):
            for kh in tl.range(0, KH_):
                for kw in tl.range(0, KW_):
                    ih = (oh - kh) // S
                    iw = (ow - kw) // S
                    valid = (oh - kh) % S == 0
                    valid = valid & ((iw - kw) % S == 0)
                    valid = valid & (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
                    valid = valid & r_mask

                    x_idx = n * X_NCH + ((c_in * H_in + ih) * W_in + iw)
                    x_val = tl.load(x_ptr + x_idx, mask=valid, other=0.0)
                    w_val = tl.load(w_ptr + ((c_out * C_IN + c_in) * KH_ + kh) * KW_ + kw)
                    acc += x_val * w_val

        acc = acc + bias_val
        acc = -acc
        out_idx = n * OUT_NCH + c_out * OUT_R + offs_r
        tl.store(out_ptr + out_idx, acc, mask=r_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.stride = stride if isinstance(stride, int) else stride[0]
        self.padding = padding if isinstance(padding, int) else padding[0]
        self.output_padding = output_padding if isinstance(output_padding, int) else output_padding[0]
        self.has_bias = bias
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, self.kernel_size,
            stride=self.stride, padding=self.padding,
            output_padding=self.output_padding, bias=bias,
        )

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        KH = KW = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        H_out = (H_in - 1) * S - 2 * P + KH + OP
        W_out = (W_in - 1) * S - 2 * P + KW + OP

        out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

        w = self.conv_transpose.weight
        b = self.conv_transpose.bias

        BLK_OUT = 16
        OUT_R = H_out * W_out
        num_row_tiles = triton.cdiv(OUT_R, BLK_OUT)
        grid = (C_out * num_row_tiles,)
        _conv_transpose_neg_kernel[grid](
            x, w, b, out,
            N, C_in, C_out,
            H_in, W_in, KH, KW,
            H_out, W_out, S, P,
            W_out, OUT_R,
            C_in * H_in * W_in, C_out * OUT_R,
            BLK_OUT=BLK_OUT,
            C_IN=C_in, KH_=KH, KW_=KW,
        )
        return out
