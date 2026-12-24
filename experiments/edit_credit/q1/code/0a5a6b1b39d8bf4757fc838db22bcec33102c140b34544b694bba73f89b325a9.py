import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------- per-tap conv-transpose (scalar accumulate, no atomics) -----------------
# y[b, co, oh, ow] = - ( sum_{ci,kh,kw} x[b,ci,ih,iw] * w[co,ci,kh,kw] + bias[co] )
# tap = ci*KHW + (kh*KW + kw)
#   ih = oh*stride - pad + kh
#   iw = ow*stride - pad + kw
# weight layout w[co,ci,kh,kw] -> w_ptr + (co*C_in + ci)*KHW + tap2,  tap2 = kh*KW+kw
#
# One program computes one output y[b,co,oh,ow] by reducing over all TAPS=C_in*KHW taps
# in fp32 (exact, no approximation).  A FIXED grid of G programs (G <= 65535, required by
# the backend) covers all B*C_out*NHW outputs via a strided exact partition:
#   program p  ->  b = (p * SQQ) // n1 ;  rem = (p * SQQ) % n1
#   co = rem // NHW ;  ohw = rem % NHW ;  oh = ohw // W_out ;  ow = ohw % W_out
#   SQQ = (M + G - 1) // G  (M = B*C_out*NHW)  ->  contiguous strided slice, exact.
# All tensor indices are scalars; every mask is rank-1.  No atomics, no cross-program sums.
@triton.jit
def _ct_kernel(x_ptr, w_ptr, bias_ptr, y_ptr,
               C_in, C_out, H_in, W_in, H_out, W_out, NHW,
               KH, KW, KHW, TAPS, stride, pad,
               M, n1, SQQ,
               HAS_BIAS: tl.constexpr, BLOCK_T: tl.constexpr):
    p = tl.program_id(0)
    g = p * SQQ

    b = g // n1
    rem = g % n1
    co = rem // NHW
    ohw = rem % NHW
    oh = ohw // W_out
    ow = ohw % W_out

    t = tl.arange(0, BLOCK_T)                 # tap index 0..TAPS-1 (1-D, rank-1)
    ci = t // KHW
    r = t % KHW
    kh = r // KW
    kw = r % KW

    ih = oh * stride - pad + kh               # 1-D
    iw = ow * stride - pad + kw               # 1-D
    valid = (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)

    x_off = (b * C_in + ci) * (H_in * W_in) + ih * W_in + iw     # 1-D
    xv = tl.load(x_ptr + x_off, mask=valid, other=0.0).to(tl.float32)

    w_off = (co * C_in + ci) * KHW + r                          # 1-D
    wv = tl.load(w_ptr + w_off).to(tl.float32)

    acc = tl.sum(xv * wv)                     # scalar fp32 over all taps

    bias = tl.load(bias_ptr + co) if HAS_BIAS else 0.0
    yv = -(acc + bias)

    y_off = (b * C_out + co) * NHW + oh * W_out + ow
    tl.store(y_ptr + y_off, yv.to(y_ptr.dtype.element_ty))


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
        TAPS = C_in * KHW
        M = B * C_out * NHW

        y = torch.empty((B, C_out, H_out, W_out), dtype=x.dtype, device=x.device)
        w = self._w_buf
        bpar = self._bias_buf

        BLOCK_T = triton.next_power_of_2(TAPS)
        G = 65535                                # fixed grid size (<= 65535, required)
        SQQ = (M + G - 1) // G
        grid = (G,)
        _ct_kernel[grid](x, w, bpar, y,
                         C_in, C_out, H_in, W_in, H_out, W_out, NHW,
                         KH, KW, KHW, TAPS, S, P,
                         M, C_out * NHW, SQQ,
                         HAS_BIAS=self.bias, BLOCK_T=BLOCK_T)
        return y
