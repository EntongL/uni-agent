import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fully-Triton 2D transposed convolution + negation (no torch conv ops).
# Per (batch, out-channel, flat-hw) program: load the K*K*in_ch input
# neighborhood and the matching [COUT, CIN, K, K] weights, one flat GEMV per
# output value (sum over ic,kh,kw in a single tl.dot, no reshape/trans), then
# subtract bias and negate. 3D grid (triton-ascend program_id axes 0,1,2 only).
#
#   out[b,oc,oh,ow] = -( bias[oc] + sum_ic sum_kh sum_kw
#                          x[b,ic,oh*S-P+kh,ow*S-P+kw] * w[oc,ic,kh,kw] )
@triton.jit
def _ct_kernel(
    X, W, B, OUT,
    CIN, COUT, HIN, WIN, HOUT, WOUT, K, S, P,
    BW: tl.constexpr, KKW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_hw = tl.program_id(2)

    oh = pid_hw // WOUT
    ow = pid_hw % WOUT

    acc = tl.zeros((1, BW), dtype=X.dtype.element_ty)
    for ic0 in tl.range(0, CIN):
        wv = tl.load(W + pid_oc * (CIN * KKW) + ic0 * KKW + tl.arange(0, BW))
        kh = tl.arange(0, BW) // K
        kw = tl.arange(0, BW) % K
        xv = tl.load(X + pid_b * (CIN * HIN * WIN) + ic0 * (HIN * WIN)
                     + (oh * S - P + kh) * WIN + (ow * S - P + kw))
        acc += tl.dot(tl.reshape(wv, (1, BW)), tl.reshape(xv, (BW, 1)))

    res = -(acc[0, 0] + tl.load(B + pid_oc))
    tl.store(OUT + pid_b * (COUT * HOUT * WOUT) + pid_oc * (HOUT * WOUT) + pid_hw, res)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias
        self.weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.02
        self.bias = torch.zeros(out_channels)

    def forward(self, x):
        x = x.contiguous()
        B, CIN, HIN, WIN = x.shape
        COUT = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        HOUT = (HIN - 1) * S - 2 * P + K + OP
        WOUT = (WIN - 1) * S - 2 * P + K + OP
        out = torch.empty((B, COUT, HOUT, WOUT), device=x.device, dtype=x.dtype)
        grid = (B, COUT, HOUT * WOUT)
        _ct_kernel[grid](x, self.weight, self.bias, out,
                         CIN, COUT, HIN, WIN, HOUT, WOUT, K, S, P, K * K, K * K)
        return out
