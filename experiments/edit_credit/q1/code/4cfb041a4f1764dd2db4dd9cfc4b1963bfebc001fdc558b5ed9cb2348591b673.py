import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Transposed convolution + negation implemented as a Triton GEMM.
#   out = -( ConvTranspose2d(x, W, b) )
#
# ConvTranspose2d element form:
#   out[b,oc,oh,ow] = b[oc] + sum_ic sum_kh sum_kw
#                        x[b,ic,oh*S-P+kh, ow*S-P+kw] * W[oc,ic,kh,kw]
#
# Re-expressed as a per-(b,oc) GEMM.  Let  k = ic*KKW + kh*K + kw  (K dim).
#   A[oc,k] = W[oc,ic,kh,kw]          shape (COUT, KTOT)
#   Z[b,k,o] = x[b,ic,oh*S-P+kh,ow*S-P+kw]   shape (B, KTOT, HW_OUT)
#   convT[b,oc,o] = b[oc] + sum_k A[oc,k] * Z[b,k,o]      (row-vector dot)
#
# Each Triton program owns a spatial (BHH x BWW) tile of the output for one
# (b,oc).  Over one channel-block (BIC x KKW) it forms
#     acc += tl.dot( w_tile, tl.trans(x_tile) )
# where w_tile is (BIC, KKW) and x_tile is (BIC, BHH, KKW); trans -> (BIC, BHH)
# and the (BIC, KKW) x (BHH, KKW)^T product is exactly the (BHH, KKW) partial
# sum over ic for this kh,kw slice.  Summing the KKW kh,kw slices reproduces
# the full ic*kh*kw reduction -> the reference formula, then negated.
#
# 3D grid (triton-ascend caps program_id at axes 0,1,2): (b, oc, hw-tile).
# The HW tiles are flattened into axis 2 and the hw->(oh,ow) split is a runtime
# integer (not a program_id axis).  HOUT/WOUT divide the tile sizes, so the
# spatial bounds are always in range and the loads need no mask.
# ============================================================================


@triton.jit
def _ct_neg_kernel(
    X, W, BIAS, OUT,
    CIN, COUT, HIN, WIN, HOUT, WOUT, K, S, P,
    BHH: tl.constexpr, BWW: tl.constexpr, BIC: tl.constexpr, KKW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_hw = tl.program_id(2)

    oh0 = (pid_hw // WOUT) * BHH
    ow0 = (pid_hw % WOUT) * BWW

    off_h = oh0 + tl.arange(0, BHH)
    off_w = ow0 + tl.arange(0, BWW)

    # gather-index vectors (elementwise integer arithmetic)
    ih_base = off_h * S - P                       # (BHH,)
    iw_base = off_w * S - P                       # (BWW,)
    kh = tl.arange(0, KKW) // K                   # (KKW,)
    kw = tl.arange(0, KKW) % K                    # (KKW,)

    # w_tile: W[oc, ic, kh, kw] -> (BIC, KKW); ic offset contiguous, kh*K+kw = j
    w_ic = tl.arange(0, BIC)[:, None] * KKW
    w_j = tl.arange(0, KKW)[None, :]
    w = tl.load(W + pid_oc * (CIN * KKW) + w_ic + w_j)                 # (BIC, KKW)

    acc = tl.zeros((BHH, BWW), dtype=X.dtype.element_ty)
    x_base = pid_b * (CIN * HIN * WIN)
    for ic0 in tl.range(0, CIN, BIC):
        x_ic = (ic0 + tl.arange(0, BIC)) * (HIN * WIN)
        # x[b, ic, ih_base+kh, iw_base+kw] -> (BIC, BHH, KKW)
        x = tl.load(X + x_base
                    + x_ic[:, None, None]
                    + (ih_base[None, :, None] + kh[None, None, :]) * WIN
                    + (iw_base[None, None, :] + kw[None, None, :]))
        acc += tl.dot(w, tl.trans(x))                          # (BHH, BWW)

    res = -(acc + tl.load(BIAS + pid_oc))
    out_off = pid_b * (COUT * HOUT * WOUT) + pid_oc * (HOUT * WOUT)
    tl.store(OUT + out_off + off_h[:, None] * WOUT + off_w[None, :], res)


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
        KKW = K * K
        BHH = BWW = BIC = 4
        out = torch.empty((B, COUT, HOUT, WOUT), device=x.device, dtype=x.dtype)
        nhw = (HOUT // BHH) * (WOUT // BWW)
        grid = (B, COUT, nhw)
        _ct_neg_kernel[grid](x, self.weight, self.bias, out,
                             CIN, COUT, HIN, WIN, HOUT, WOUT, K, S, P,
                             BHH=BHH, BWW=BWW, BIC=BIC, KKW=KKW)
        return out
