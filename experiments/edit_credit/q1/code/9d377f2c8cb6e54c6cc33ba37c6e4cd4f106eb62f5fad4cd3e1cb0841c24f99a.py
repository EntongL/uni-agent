import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_neg_kernel(
    x_ptr,          # [N, C_in, H_in, W_in] (fp16)
    w_ptr,          # [C_in, C_out, KH, KW] (fp16)
    b_ptr,          # [C_out]
    out_ptr,        # [N, C_out, H_out, W_out] (fp16), pre-zeroed
    N, C_in, C_out,
    H_in, W_in,
    S, P,
    OUT_W,  # = W_out
    OUT_R,  # = H_out * W_out
    X_NCH,  # = C_in * H_in * W_in (per-n stride)
    OUT_NCH,  # = C_out * H_out * W_out (per-n stride)
    HAS_BIAS: tl.constexpr,
    BLK_OUT: tl.constexpr,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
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

    bias_val = tl.load(b_ptr + c_out).to(tl.float32) if HAS_BIAS else 0.0

    for n in range(N):
        # Accumulate in fp32 to match torch conv_transpose2d's internal fp32
        # accumulation, then cast to fp16 once at store. Keeping the whole
        # dot-sum at fp32 precision limits rounding to the single fp16 output
        # round (~1e-5), well within the fp16 tolerance band.
        acc = tl.zeros((BLK_OUT,), dtype=tl.float32)
        for ci in range(C_IN):
            for kh in range(KH_):
                for kw in range(KW_):
                    # out[oh,ow] += x[ci,ih,iw] * w[ci,c_out,kh,kw]
                    #   where oh = kh + S*ih - P  =>  ih = (oh + P - kh) // S
                    a = oh + P - kh
                    bo = ow + P - kw
                    inb = (a % S == 0) & (bo % S == 0)
                    ih = a // S
                    iw = bo // S
                    inb = inb & (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
                    valid = inb & r_mask
                    ih_c = tl.where(inb, ih, 0)
                    iw_c = tl.where(inb, iw, 0)
                    x_idx = n * X_NCH + ((ci * H_in + ih_c) * W_in + iw_c)
                    x_val = tl.load(x_ptr + x_idx, mask=valid, other=0.0).to(tl.float32)
                    w_val = tl.load(w_ptr + ((ci * C_OUT + c_out) * KH_ + kh) * KW_ + kw).to(tl.float32)
                    acc = acc + x_val * w_val
        acc = -acc - bias_val
        out_idx = n * OUT_NCH + c_out * OUT_R + offs_r
        tl.store(out_ptr + out_idx, acc.to(out_ptr.dtype.element_ty), mask=r_mask)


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

        # Zero-init and materialize the full output tensor before the kernel
        # runs: every element is realized (so no downstream op ever sees a
        # lazily-built partial tensor), and each (n, c_out) region starts at 0.
        out = torch.zeros((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

        w = self.conv_transpose.weight
        b = self.conv_transpose.bias

        BLK_OUT = 16
        OUT_R = H_out * W_out
        num_row_tiles = triton.cdiv(OUT_R, BLK_OUT)
        grid = (C_out * num_row_tiles,)
        _conv_transpose_neg_kernel[grid](
            x, w, b, out,
            N, C_in, C_out,
            H_in, W_in, S, P,
            W_out, OUT_R,
            C_in * H_in * W_in, C_out * OUT_R,
            HAS_BIAS=self.has_bias,
            BLK_OUT=BLK_OUT,
            C_IN=C_in, C_OUT=C_out, KH_=KH, KW_=KW,
        )
        return out
