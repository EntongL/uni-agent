import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leakyrelu_elu_kernel(
    X, Out,
    C, H, W, OH, OW,
    NEG_SLOPE,
    KKH: tl.constexpr,
    KKW: tl.constexpr,
    BLOCK_W: tl.constexpr,
    NEG_INF: tl.constexpr,
):
    pid0 = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    n = pid0 // C
    c = pid0 % C

    w0 = ow * KKW
    h0 = oh * KKH

    owv = tl.arange(0, BLOCK_W)
    wmask = owv < KKW
    base = X + (n * C + c) * (H * W)

    maxv = tl.full((BLOCK_W,), NEG_INF, dtype=X.dtype.element_ty)
    for hi in tl.static_range(KKH):
        hh_ = h0 + hi
        x = tl.load(base + hh_ * W + (w0 + owv), mask=wmask, other=NEG_INF)
        maxv = tl.maximum(maxv, x)

    y = tl.where(maxv >= 0.0, maxv, maxv * NEG_SLOPE)
    y = tl.where(y > 0.0, y, tl.exp(y) - 1.0)

    out_base = Out + (n * C + c) * (OH * OW) + (oh * OW + owv)
    tl.store(out_base, y, mask=wmask)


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

        _maxpool2d_leakyrelu_elu_kernel[(N * C, OH, OW)](
            x, out, C, H, W, OH, OW, 0.01,
            KKH=kh, KKW=kw, BLOCK_W=BLOCK_W,
            NEG_INF=float("-inf"),
        )
        return out
