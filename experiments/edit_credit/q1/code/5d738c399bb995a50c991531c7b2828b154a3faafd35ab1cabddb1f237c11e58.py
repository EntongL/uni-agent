import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leakyrelu_elu_kernel(
    X, Out,
    N, C, H, W, OH, OW,
    KKH, KKW,
    NEG_SLOPE,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    NEG_INF: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C * OH * OW)
    r = pid % (C * OH * OW)
    c = r // (OH * OW)
    r2 = r % (OH * OW)
    oh = r2 // OW
    ow = r2 % OW

    owv = tl.arange(0, BLOCK_W)
    hh = tl.arange(0, BLOCK_H)

    h0 = oh * KKH
    w0 = ow * KKW

    # window offsets
    widx = w0 + tl.arange(0, KKW)
    hidx = h0 + tl.arange(0, KKH)

    in_base = X + (n * C + c) * (H * W)
    out_base = Out + (n * C + c) * (OH * OW)

    # hmask: 2D [BLOCK_H, 1]
    hmask = hh[:, None] < KKH
    wmask = owv[None, :] < KKW
    valid2d = hmask & wmask  # [BLOCK_H, BLOCK_W]

    maxv = tl.full((BLOCK_H, BLOCK_W), NEG_INF, dtype=X.dtype.element_ty)
    for hi in tl.static_range(KKH):
        for wi in tl.static_range(KKW):
            hh_ = h0 + hi
            ww_ = w0 + wi
            src = in_base + (hh_ * W + ww_)
            x = tl.load(src + owv, mask=owv < W, other=NEG_INF)
            x = tl.where(valid2d, x, NEG_INF)
            maxv = tl.maximum(maxv, x)

    # maxv [BLOCK_H, BLOCK_W]; row hi is valid when hi<KKH
    # reduce over hi (dim 0) -> [BLOCK_W]
    pooled = tl.max(maxv, 0)  # [BLOCK_W]

    wmask_out = owv < KKW
    pooled = tl.where(wmask_out, pooled, NEG_INF)

    # LeakyReLU
    y = tl.where(pooled >= 0.0, pooled, pooled * NEG_SLOPE)
    # ELU: x if x>0 else exp(x)-1
    y = tl.where(y > 0.0, y, tl.exp(y) - 1.0)

    outp = out_base + (oh * OW + owv)
    tl.store(outp, y, mask=owv < KKW)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        OH = H - kh + 1
        OW = W - kw + 1
        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(kw)
        BLOCK_H = triton.next_power_of_2(kh)

        def grid(meta):
            return (N * C * OH * OW,)

        _maxpool2d_leakyrelu_elu_kernel[grid](
            x, out, N, C, H, W, OH, OW, kh, kw, 0.01,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, NEG_INF=float("-inf"),
        )
        return out
