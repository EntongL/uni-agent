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
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nc = tl.program_id(1)
    n = nc // C
    c = nc % C
    oh = pid
    h0 = oh * KKH

    obase = Out + (nc * OH + oh) * OW
    w = tl.arange(0, BLOCK_W)
    for w0 in range(0, OW, BLOCK_W):
        wmask = w < (OW - w0)
        acc = tl.full((BLOCK_W,), float("-inf"), dtype=X.dtype.element_ty)
        for hi in range(KKH):
            x = tl.load(X + (nc * H + h0 + hi) * W + (w0 + w), mask=wmask, other=float("-inf"))
            acc = tl.maximum(acc, x)
        y = tl.where(acc >= 0.0, acc, acc * NEG_SLOPE)
        y = tl.where(y > 0.0, y, tl.exp(y) - 1.0)
        tl.store(obase + (w0 + w), y, mask=wmask)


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
        _maxpool2d_leakyrelu_elu_kernel[(OH, N * C)](
            x, out, N, C, H, W, OH, OW, kh, kw, 0.01,
            BLOCK_W=BLOCK_W,
        )
        return out
