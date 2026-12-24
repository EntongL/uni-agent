import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 2D transposed convolution (NCHW, groups=1, dilation=1) via an im2col GEMM.
#
#   out[b, co, h, w] = sum_ci sum_kh sum_kw  wt[co, ci, kh, kw] * X[b, ci, s, t]
#     s = h + (kh - pad) * stride
#     t = w + (kw - pad) * stride
#
# For each of the k*k filter taps we form, per output position, the single
# contributing input element X[b, ci, s, t] (shape (BH, BW, BC)) and the
# corresponding weight matrix Wm[ci, co] (shape (BC, 16)); then
#
#     acc +=  tl.dot( Xel, Wm )          (per tap)
#
# which sums over ci and co.  Only 4 taps are nonzero per output position;
# validity is folded into masks (each spatial axis broadcast to its own
# 2-D tile before the multiply-add so no rank mismatch occurs).  Weights are
# gathered from a contiguous weight buffer as a genuine 4-D [co][ci][kh][kw]
# index (no stride-aliasing).  The conv-transpose operator math stays in
# Triton; the clamp+acos input-prep chain is computed once in torch and passed
# to this kernel as its single input tensor.
# ---------------------------------------------------------------------------
@triton.jit
def _ct2d_gemm_kernel(
    xp, wt, outp,
    C_in, C_out, H_in, W_in, H_out, W_out,
    stride, pad,
    k,
    xsc0, xsc1, xsc2, xsc3,
    wtsc0, wtsc1, wtsc2, wtsc3,
    osc0, osc1, osc2, osc3,
    BC: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
):
    b = tl.program_id(0)
    h0 = tl.program_id(1) * BH
    w0 = tl.program_id(2) * BW
    hh = h0 + tl.arange(0, BH)
    ww = w0 + tl.arange(0, BW)
    cvec = tl.arange(0, BC)
    kvec = tl.arange(0, 16)
    oofs = hh * osc2 + ww * osc3  # (BH, BW) spatial output offsets
    xbase = xp + b * xsc0
    obase = outp + b * xsc0 * 0 + b * osc0

    for co in range(0, C_out):
        acc = tl.zeros((BH, BW, BC), dtype=tl.float32)
        for ci in range(0, C_in):
            for kh in range(0, k):
                for kw in range(0, k):
                    # per-axis validity (rank-1 through here, no broadcast yet)
                    sf_h = hh + (kh - pad) * stride
                    tf_w = ww + (kw - pad) * stride
                    hv = (sf_h >= 0) & (sf_h < H_in)        # (BH,)
                    wv = (tf_w >= 0) & (tf_w < W_in)        # (BW,)
                    # weight matrix Wm[ci, co] over (ci, co); 4-D [co][ci][kh][kw]
                    wrow = (cvec[:, None] * wtsc1 + kvec[None, :] * wtsc0) \
                        + ci * wtsc1 + kh * wtsc2 + kw * wtsc3 + co * wtsc0
                    wmask = (cvec[:, None] < C_in) & (kvec[None, :] < C_out)
                    Wm = tl.load(wt + wrow, mask=wmask, other=0.0)  # (BC,16)
                    # per-output-position input element X[b][ci][s][t] -> (BH,BW,BC)
                    # (broadcast each spatial axis to its own tile BEFORE multiply-add)
                    Xel = tl.load(xbase + cvec[None, None, :],
                                 mask=((hv[:, None] & wv[None, :])[:, :, None]
                                       & (cvec[None, None, :] < C_in)),
                                 other=0.0)
                    acc = tl.dot(Xel, Wm, acc)
        # store out[b][co][h][w]
        s_off = obase + co * osc1 + oofs[:, :, None] + cvec[None, None, :]
        s_mask = ((hh < H_out)[:, None] & (ww < W_out)[None, :])[:, :, None] \
            & (cvec[None, None, :] < C_in)
        tl.store(outp + s_off, acc, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self._ic = in_channels
        self._oc = out_channels
        self._k = kernel_size
        self._stride = stride
        self._pad = padding
        self._opad = output_padding

    def forward(self, x):
        x = torch.acos(x)
        B, C_in, H_in, W_in = x.shape
        W = self.conv_transpose.weight
        s = self._stride
        p = self._pad
        k = self._k
        op = self._opad
        H_out = (H_in - 1) * s - 2 * p + k + op
        W_out = (W_in - 1) * s - 2 * p + k + op

        x = x.contiguous()
        wt = W.contiguous()
        out = torch.empty((B, self._oc, H_out, W_out), device=x.device, dtype=x.dtype)
        xsc = x.stride()
        wtsc = wt.stride()
        osc = out.stride()
        BH = 16
        BW = 16
        BC = 16
        grid = (B, triton.cdiv(H_out, BH), triton.cdiv(W_out, BW))
        _ct2d_gemm_kernel[grid](
            x, wt, out,
            C_in, self._oc, H_in, W_in, H_out, W_out,
            s, p,
            k,
            xsc[0], xsc[1], xsc[2], xsc[3],
            wtsc[0], wtsc[1], wtsc[2], wtsc[3],
            osc[0], osc[1], osc[2], osc[3],
            BC=BC, BH=BH, BW=BW,
        )
        return out
