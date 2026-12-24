import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 2D conv-transpose with 2D weight w[o, c, ky, kx] (c stride 1), 128 programs
# loop tile over batch.  Reads input[b, i, ky, kx] and writes out[b, o, oy, ox]
# directly (no atomics), computing out[b,o,oy,ox] = sum_{c,ky,kx}
#   w[o,c,ky,kx] * in[b, c, ky+(oy*sy-py), kx+(ox*sx-px)].
# ---------------------------------------------------------------------------
@triton.jit
def _convT_kernel(x_ptr, w_ptr, out_ptr,
                  B, H, W, H2, W2,
                  Ci, Co, KH, KW, SY, SX, PY, PX,
                  BM: tl.constexpr, CI: tl.constexpr, COC: tl.constexpr):
    pid = tl.program_id(0)
    nb = tl.cdiv(B, BM)
    for m0 in tl.range(pid, nb, tl.num_programs(0)):
        m_base = m0 * BM
        m = m_base + tl.arange(0, BM)
        m_mask = m < B
        for oy in tl.static_range(H2):
            for ox in tl.static_range(W2):
                for c0 in tl.static_range(0, Co, COC):
                    oc = c0 + tl.arange(0, COC)
                    for cy in tl.static_range(KH):
                        for cx in tl.static_range(KW):
                            iy = oy * SY + cy - PY
                            ix = ox * SX + cx - PX
                            iy_ok = (iy >= 0) & (iy < H)
                            ix_ok = (ix >= 0) & (ix < W)
                            iy_c = tl.where(iy_ok, iy, 0)
                            ix_c = tl.where(ix_ok, ix, 0)
                            # acc[oc, ci]
                            acc = tl.zeros((COC, CI), tl.float32)
                            for ic in tl.static_range(Ci):
                                xp = x_ptr + ((m[:, None] * CI + ic) * H + iy_c) * W + ix_c
                                xv = tl.load(xp, mask=m_mask[:, None], other=0.0).to(tl.float32)
                                xv = tl.where(iy_ok & ix_ok, xv, 0.0)
                                wp = w_ptr + (oc[:, None] * KH + cy) * KW + cx
                                wv = tl.load(wp)
                                acc += wv * xv[None, :]
                            op = out_ptr + (m[:, None] * Co + oc[None, :]) * H2 * W2 + oy * W2 + ox
                            tl.store(op, acc.T, mask=m_mask[:, None])


# ---------------------------------------------------------------------------
# Capture per-(batch, spatial) cumsum start: resid[b, hw] = x[b,0,hw]+bias[0].
# Runs BEFORE the cumsum store (store only writes oc>=1, so resid is untouched).
# ---------------------------------------------------------------------------
@triton.jit
def _resid_kernel(x_ptr, bias_ptr, resid_ptr, B, HW):
    b = tl.program_id(0)
    hw = tl.program_id(1)
    v = tl.load(x_ptr + (b * HW + hw)).to(tl.float32)
    bv = tl.load(bias_ptr).to(tl.float32)
    tl.store(resid_ptr + b * HW + hw, v + bv)


# ---------------------------------------------------------------------------
# Inclusive cumsum along channel dim with scalar fold (fold[b,oc-1]=x[b,oc-1,hw]+base).
# resv[b,oc,hw] = base[b,hw] + x[b,oc,hw] + bias[oc]
# out[b,oc,hw]  = resv + fold   (oc>=1)
# ---------------------------------------------------------------------------
@triton.jit
def _cumsum_kernel(x_ptr, bias_ptr, resid_ptr, out_ptr, B, Co, HW, CoC: tl.constexpr):
    hw = tl.program_id(0)
    b = tl.program_id(1)
    base = tl.load(resid_ptr + b * HW + hw).to(tl.float32)
    fold = base
    for oc in tl.range(0, Co):
        resv = base + tl.load(x_ptr + (b * Co + oc) * HW + hw).to(tl.float32) + tl.load(bias_ptr + oc).to(tl.float32)
        if oc > 0:
            tl.store(out_ptr + (b * Co + oc) * HW + hw, fold + resv)
        fold = resv


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._w2d = None
        self._bias32 = None

    def _prep(self, x):
        B, Ci, H, W = x.shape
        K = self.kernel_size
        Co = self.out_channels
        SY = SX = self.stride
        PY = PX = self.padding
        H2 = H * SY - 2 * PY + K + self.output_padding
        W2 = W * SX - 2 * PX + K + self.output_padding
        HW = H2 * W2
        self._w2d = self.conv_transpose.weight.permute(0, 2, 3, 1).contiguous().to(torch.float32)
        self._bias32 = self.bias.reshape(-1).to(torch.float32)
        self._B = B
        self._Ci = Ci
        self._H = H
        self._W = W
        self._Co = Co
        self._H2 = H2
        self._W2 = W2
        self._HW = HW
        self._out32 = torch.empty((B, Co, H2, W2), dtype=torch.float32, device=x.device)

    def forward(self, x):
        if self._w2d is None:
            self._prep(x)
        x32 = x.contiguous().to(torch.float32)
        B, Ci, H, W = x.shape
        Co = self._Co
        H2, W2, HW = self._H2, self._W2, self._HW
        K = self.kernel_size
        SY = SX = self.stride
        PY = PX = self.padding
        out32 = self._out32
        w2d = self._w2d
        bias32 = self._bias32

        resid = torch.empty((B, HW), dtype=torch.float32, device=x.device)
        _convT_kernel[(128,)](x32, w2d, out32, B, H, W, H2, W2,
                              Ci, Co, K, K, SY, SX, PY, PX,
                              BM=16, CI=Ci, COC=Co, num_warps=4)
        _resid_kernel[(B, HW)](x32, bias32, resid, B, HW, num_warps=1)
        _cumsum_kernel[(HW, B)](x32, bias32, resid, out32, B, Co, HW, CoC=Co, num_warps=1)
        return out32.to(x.dtype)
