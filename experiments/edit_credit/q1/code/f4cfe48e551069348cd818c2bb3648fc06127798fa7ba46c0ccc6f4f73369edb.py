import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lr_round_f32(xp, wp, bp, yp, B, I, OCH, O,
                  BM: tl.constexpr, OCH_: tl.constexpr, I_: tl.constexpr):
    pid = tl.program_id(0)
    br = pid * BM + tl.arange(0, BM)
    orow = tl.arange(0, OCH_)
    kk = tl.arange(0, I_)
    bm = br < B
    om = orow < OCH
    omr = orow < O
    bm2 = bm[:, None]
    om2 = om[None, :]
    omr2 = omr[None, :]
    kmi = kk < I_
    xb = tl.load(xp + br[:, None] * I_ + kk[None, :], mask=bm2 & kmi[None, :], other=0.0)
    wb = tl.load(wp + orow[:, None] * I_ + kk[None, :], mask=om2 & kmi[None, :], other=0.0)
    x3 = tl.reshape(xb, (BM, I_, 1))
    w3 = tl.reshape(wb, (1, I_, OCH_))
    p3 = x3 * w3
    s3 = tl.sum(p3, 1)
    bv = tl.load(bp + orow, mask=om, other=0.0)
    bv2 = tl.reshape(bv, (1, OCH_))
    acc = s3 + bv2
    rv = tl.floor(acc + 0.5)
    tl.store(yp + br[:, None] * O + orow[None, :], rv, mask=bm2 & omr2)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        xc = x.contiguous()
        B = xc.shape[0]
        I = xc.shape[1]
        O = self.out_features
        yc = torch.empty((B, O), dtype=xc.dtype, device=xc.device)
        if B == 0 or O == 0:
            return yc
        w2 = self.linear.weight.contiguous()
        b2 = self.bias.contiguous()
        if O >= 16:
            OCH = O
        else:
            OCH = triton.next_power_of_2(O)
        BM = triton.next_power_of_2(B)
        if BM < 1:
            BM = 1
        if BM > B:
            BM = B
        _lr_round_f32[(triton.cdiv(B, BM),)](xc, w2, b2, yc, B, I, OCH, O, BM=BM, OCH_=OCH, I_=I)
        return yc
