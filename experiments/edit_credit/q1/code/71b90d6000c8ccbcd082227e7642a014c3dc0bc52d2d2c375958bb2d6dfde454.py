import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leakyrelu_elu_kernel(
    X, Out,
    H, W, OH, OW,
    NEG_SLOPE,
    KKH: tl.constexpr,
    KKW: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    NEG_INF: tl.constexpr,
):
    nc = tl.program_id(0)
    oh = tl.program_id(1)
    b0 = tl.program_id(2)
    bsz = tl.num_programs(2)

    for it in range(0, tl.cdiv(OW, BLOCK_OW)):
        b = b0 + it * bsz
        if b * BLOCK_OW < OW:
            owv = b * BLOCK_OW + tl.arange(0, BLOCK_OW)
            wmask = owv < OW
            w0 = owv * KKW

            maxv = tl.full((BLOCK_OW,), NEG_INF, dtype=X.dtype.element_ty)
            for hi in tl.static_range(KKH):
                src_h = oh * KKH + hi
                ptr = X + nc * (H * W) + src_h * W + w0
                x = tl.load(ptr, mask=wmask, other=NEG_INF)
                maxv = tl.maximum(maxv, x)

            y = tl.where(maxv >= 0.0, maxv, maxv * NEG_SLOPE)
            y = tl.where(y > 0.0, y, tl.exp(y) - 1.0)

            optr = Out + nc * (OH * OW) + (oh * OW + owv)
            tl.store(optr, y, mask=wmask)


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

        BLOCK_OW = 32
        bsz = 8
        grid = (N * C, OH, bsz)
        _maxpool2d_leakyrelu_elu_kernel[grid](
            x, out, H, W, OH, OW, 0.01,
            KKH=kh, KKW=kw, BLOCK_OW=BLOCK_OW,
            NEG_INF=float("-inf"),
        )
        return out
