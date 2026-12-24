import torch
import torch.nn as nn
import triton
import triton.language as tl


# ------------------------- split-K conv-transpose GEMM (atomic) -------------------------
# out[b, co, oh, ow]  +=  sum over taps in chunk k  of  x[b,ci,ih,iw] * w[co,ci,kh,kw]
# weight layout w[co,ci,kh,kw]  ->  w_ptr + (ci*KHW + tap)*C_out + co,  tap = kh*KW + kw
# tap index t = ci*KHW + tap ;  t = k*TPC + (ci*TPC + r)  ;  r = kh*KW + kw
# axis0 = b*KSPLIT + k ; axis1 = co_tile (64) ; axis2 = p = ph*KW + pw
@triton.jit
def _ct_splitk_kernel(x_ptr, w_ptr, out_ptr,
                      C_in, C_out, H_in, W_in, H_out, W_out,
                      KH, KW, KHW, stride, pad, NHW,
                      KSPLIT, TPC,
                      BLOCK_CO: tl.constexpr, BLOCK_T: tl.constexpr):
    k0 = tl.program_id(0)
    co_tile = tl.program_id(1)
    p = tl.program_id(2)
    b = k0 // KSPLIT
    k = k0 % KSPLIT

    ph = p // KW
    pw = p % KW
    oh = p * stride - pad + ph
    ow = (p // KH) * stride - pad + pw

    ci_idx = tl.arange(0, BLOCK_CO)          # 64
    co = co_tile * BLOCK_CO + ci_idx
    t_idx = tl.arange(0, BLOCK_T)            # 16
    ci = (k * TPC + ci_idx * TPC) // KHW
    tap = (k * TPC + ci_idx * TPC) % KHW
    kh = tap // KW
    kw = tap % KW
    t = ci * KHW + tap

    ih = oh * stride - pad + kh
    iw = ow * stride - pad + kw
    x_off = (b * C_in + ci) * (H_in * W_in) + ih * W_in + iw
    valid_in = (ci < C_in) & (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
    valid_x = valid_in & (t_idx == 0)

    w_off = (ci * KHW + tap) * C_out + co
    valid_w = (ci < C_in) & (co < C_out)
    valid_xw = valid_in & (co < C_out)

    xvec = tl.load(x_ptr + x_off, mask=valid_x, other=0.0)
    wvec = tl.load(w_ptr + w_off, mask=valid_w, other=0.0)

    prod = xvec[None, :] * wvec[:, None]
    acc = tl.sum(prod, 1)

    out_off = (b * NHW + oh * W_out + ow) * C_out + co
    tl.atomic_add(out_ptr + out_off, acc, mask=valid_xw)


# ------------------------- finalize: y = -(out + bias) -------------------------
@triton.jit
def _finalize_kernel(out_ptr, bias_ptr, y_ptr,
                     M, C_out, NHW, HAS_BIAS: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_CO: tl.constexpr):
    pid_m = tl.program_id(0)
    m0 = pid_m * BLOCK_M
    cm = tl.arange(0, BLOCK_CO)              # 64
    mm = tl.arange(0, BLOCK_M)
    m = m0 + mm * C_out + cm
    bias = tl.load(bias_ptr + cm) if HAS_BIAS else 0.0
    val = tl.load(out_ptr + m)
    y = -(val + bias)
    tl.store(y_ptr + m, y)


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
        KHW = KH * KW
        S = self.stride
        P = self.padding

        H_out, W_out = self._compute_out_shape(H_in, W_in)
        NHW = H_out * W_out
        M = B * NHW
        TAPS = C_in * KHW

        y = torch.empty((B, C_out, H_out, W_out), dtype=x.dtype, device=x.device)
        out_f32 = torch.empty((B, NHW, C_out), dtype=torch.float32, device=x.device)

        w = self._w_buf
        bpar = self._bias_buf

        KSPLIT = 8
        TPC = KHW // KSPLIT
        BLOCK_CO = 64
        BLOCK_T = TPC
        co_tiles = triton.cdiv(C_out, BLOCK_CO)
        p_tiles = KH * KW

        grid = (B * KSPLIT, co_tiles, p_tiles)
        _ct_splitk_kernel[grid](x, w, out_f32,
                                C_in, C_out, H_in, W_in, H_out, W_out,
                                KH, KW, KHW, S, P, NHW,
                                KSPLIT, TPC,
                                BLOCK_CO=BLOCK_CO, BLOCK_T=BLOCK_T)

        BLOCK_M = 64
        BLOCK_CO = 64
        grid_f = (triton.cdiv(M, BLOCK_M),)
        _finalize_kernel[grid_f](out_f32, bpar, y, M, C_out, NHW,
                                 HAS_BIAS=self.bias,
                                 BLOCK_M=BLOCK_M, BLOCK_CO=BLOCK_CO)
        return y
