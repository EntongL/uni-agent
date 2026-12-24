import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_activation_projection_affine(
    X_IN, W_ORIG, LB_IN, MB_IN, Y_OUT,
    leaky_gate,
    M_dyn, N_dyn, K_dyn,
    BM_C: tl.constexpr, BN_C: tl.constexpr, BK_C: tl.constexpr,
):
    pidM = tl.program_id(0)
    pidN = tl.program_id(1)

    rOff = pidM * BM_C + tl.arange(0, BM_C)
    cOff = pidN * BN_C + tl.arange(0, BN_C)
    rValid = rOff < M_dyn
    cValid = cOff < N_dyn

    accF32 = tl.zeros((BM_C, BN_C), dtype=tl.float32)

    kBase = 0
    while kBase < K_dyn:
        kOff = kBase + tl.arange(0, BK_C)
        kValid = kOff < K_dyn

        xMask2d = rValid[:, None] & kValid[None, :]
        xSeg = tl.load(X_IN + rOff[:, None] * K_dyn + kOff[None, :], mask=xMask2d, other=0.0)
        actSeg = tl.exp(xSeg) - 1.0
        actSeg = tl.where(actSeg > 0.0, actSeg, actSeg * leaky_gate)

        # W_ORIG shape (N, K) row-major. Need (BK, BN) tile = W[c, k]^T
        # Element [ki, cj] = W_ORIG[cOff[cj], kOff[ki]] at addr cOff[cj]*K + kOff[ki]
        wMask2d = kValid[:, None] & cValid[None, :]
        wSegT = tl.load(W_ORIG + cOff[None, :] * K_dyn + kOff[:, None], mask=wMask2d, other=0.0)

        accF32 = tl.dot(actSeg, wSegT, accF32)
        kBase += BK_C

    lbSeg = tl.load(LB_IN + cOff, mask=cValid, other=0.0)
    mbSeg = tl.load(MB_IN + cOff, mask=cValid, other=0.0)
    accF32 += (lbSeg + mbSeg)[None, :]

    yMask2d = rValid[:, None] & cValid[None, :]
    tl.store(Y_OUT + rOff[:, None] * N_dyn + cOff[None, :], accF32, mask=yMask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._gate = float(negative_slope)

    def forward(self, x):
        Mq = x.shape[0]
        Kq = x.shape[1]
        Nq = self.linear.out_features

        yBuf = torch.empty((Mq, Nq), device=x.device, dtype=x.dtype)

        BMv = 16
        BNv = 16
        BKv = 16

        gridMd = (Mq + BMv - 1) // BMv
        gridNd = (Nq + BNv - 1) // BNv

        _fused_activation_projection_affine[(gridMd, gridNd)](
            x, self.linear.weight, self.linear.bias, self.bias, yBuf,
            self._gate,
            Mq, Nq, Kq,
            BM_C=BMv, BN_C=BNv, BK_C=BKv,
        )
        return yBuf
