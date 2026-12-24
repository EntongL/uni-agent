import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------- seed bias (once per forward) -----------------------------
@triton.jit
def _seed_bias_kernel(bias_ptr, out_ptr, M,
                      C_out, NHW,
                      BLOCK_M: tl.constexpr, BLOCK_CO: tl.constexpr):
    pid_m = tl.program_id(0)
    m0 = pid_m * BLOCK_M
    m = m0 + tl.arange(0, BLOCK_M)
    cm = m % C_out
    mm = m // C_out
    bias = tl.load(bias_ptr + cm).to(tl.float32)
    out_ptr += mm * C_out
    tl.store(out_ptr + cm, bias)


# ----------------------------- split-K conv-transpose (GEMM form) -----------------------------
# one program: one (c_out, ph, pw) tile, one of KSPLIT chunks of the (c_in, kh, kw) taps
# out[b, co, oh, ow] += sum over (ci,kh,kw) x[b,ci,ih,iw] * w[co,ci,kh,kw]
# with  ih = oh*stride - pad + kh ; iw = ow*stride - pad + kw
@triton.jit
def _ct_splitk_kernel(x_ptr, w_ptr, out_ptr,
                      C_in, C_out, H_in, W_in, H_out, W_out,
                      KH, KW, stride, pad,
                      NHW,
                      KSPLIT, TAPS_PER,
                      BLOCK_CO: tl.constexpr, BLOCK_T: tl.constexpr):
    b = tl.program_id(0)
    co_tile = tl.program_id(1)
    p = tl.program_id(2)          # 0..(KH*KW-1)
    k = tl.program_id(3)          # 0..KSPLIT-1

    ph = p // KW
    pw = p % KW
    oh = p * stride - pad + ph
    ow = (p // KH) * stride - pad + pw
    valid_out = (oh >= 0) & (oh < H_out) & (ow >= 0) & (ow < W_out)

    co = co_tile * BLOCK_CO + tl.arange(0, BLOCK_CO)
    t = k * TAPS_PER + tl.arange(0, BLOCK_T)
    t_valid = t < TAPS_PER

    # decompose tap index t = ci*(KH*KW) + kh*KW + kw
    ci = t // (KH * KW)
    rem = t % (KH * KW)
    kh = rem // KW
    kw = rem % KW

    # input pixel
    ih = oh * stride - pad + kh
    iw = ow * stride - pad + kw
    valid_in = (ci < C_in) & (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
    valid = valid_in & valid_out & t_valid

    # x[b, ci, ih, iw]
    x_off = (b * C_in + ci) * (H_in * W_in) + ih * W_in + iw
    xvec = tl.load(x_ptr + x_off, mask=valid, other=0.0).to(tl.float32)

    # w[co, ci, kh, kw]
    w_off = (ci * (KH * KW) + kh * KW + kw) * C_out + co
    wvec = tl.load(w_ptr + w_off, mask=valid, other=0.0).to(tl.float32)

    acc = tl.sum(xvec[None, :] * wvec[:, None], 1)

    # out[b, co, oh, ow]
    out_off = (b * NHW + oh * W_out + ow) * C_out + co
    tl.atomic_add(out_ptr + out_off, acc, mask=(valid_out & (co < C_out)))


# ----------------------------- finalize: negate + cast -----------------------------
@triton.jit
def _finalize_kernel(out_ptr, y_ptr, M,
                     C_out, NHW,
                     BLOCK_M: tl.constexpr, BLOCK_CO: tl.constexpr):
    pid_m = tl.program_id(0)
    m0 = pid_m * BLOCK_M
    m = m0 + tl.arange(0, BLOCK_M)
    cm = m % C_out
    mm = m // C_out
    val = tl.load(out_ptr + m).to(tl.float32)
    y = -val
    y_ptr += mm * C_out
    tl.store(y_ptr + cm, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        # keep the reference's exact parameter distribution via a transient ConvTranspose2d
        tmp = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )
        self.register_buffer("_w_buf", tmp.weight.detach().clone())
        if bias:
            self.register_buffer("_bias_buf", tmp.bias.detach().clone())
        else:
            self.register_buffer("_bias_buf", torch.empty(0, dtype=torch.float32))

    def _compute_out_shape(self, H_in, W_in):
        k = self.kernel_size
        s = self.stride
        p = self.padding
        op = self.output_padding
        H_out = (H_in - 1) * s - 2 * p + k + op
        W_out = (W_in - 1) * s - 2 * p + k + op
        return H_out, W_out

    def forward(self, x):
        B, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        KH = KW = self.kernel_size
        S = self.stride
        P = self.padding

        H_out, W_out = self._compute_out_shape(H_in, W_in)
        NHW = H_out * W_out
        M = B * NHW
        TAPS = C_in * KH * KW

        y = torch.empty((B, C_out, H_out, W_out), dtype=x.dtype, device=x.device)
        out_f32 = torch.empty((B, NHW, C_out), dtype=torch.float32, device=x.device)

        w = self._w_buf.to(torch.float32).contiguous()
        if self.bias:
            bpar = self._bias_buf.to(torch.float32).contiguous()
            BLOCK_M_B = 64
            grid_b = (triton.cdiv(M, BLOCK_M_B),)
            _seed_bias_kernel[grid_b](bpar, out_f32, M, C_out, NHW,
                                      BLOCK_M=BLOCK_M_B, BLOCK_CO=1)
        else:
            out_f32.zero_()

        xs = x.to(torch.float32).contiguous()

        KSPLIT = 8
        TAPS_PER = TAPS // KSPLIT
        BLOCK_CO = 64
        BLOCK_T = 32
        co_tiles = triton.cdiv(C_out, BLOCK_CO)
        p_tiles = KH * KW

        grid = (B, co_tiles, p_tiles, KSPLIT)
        _ct_splitk_kernel[grid](xs, w, out_f32,
                                C_in, C_out, H_in, W_in, H_out, W_out,
                                KH, KW, S, P,
                                NHW,
                                KSPLIT, TAPS_PER,
                                BLOCK_CO=BLOCK_CO, BLOCK_T=BLOCK_T)

        BLOCK_M = 256
        grid_f = (triton.cdiv(M, BLOCK_M),)
        _finalize_kernel[grid_f](out_f32, y, M, C_out, NHW,
                                 BLOCK_M=BLOCK_M, BLOCK_CO=1)
        return y
