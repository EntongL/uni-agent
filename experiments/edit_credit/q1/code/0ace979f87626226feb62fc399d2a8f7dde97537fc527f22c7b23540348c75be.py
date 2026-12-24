import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    C,              # input channels (x.shape[1])
    P,              # channels - C (number of t1/t2 channels)
    W,              # trailing spatial size (H * W)
    DIVISOR,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)          # 0..C-1 : input channel
    w0 = tl.program_id(1)         # 0..W/BLOCK-1
    w = w0 * BLOCK + tl.arange(0, BLOCK)
    wmask = w < W

    if n < C:
        # region 0: x[:, n, :] / DIVISOR
        base = n * W
        v = tl.load(x_ptr + base + w, mask=wmask, other=0.0) / DIVISOR
        # out channel n lives at (n, :, :)
        tl.store(out_ptr + n * W + w, v, mask=wmask)
    elif n < C + P:
        # region 1: tensor1 channel (n - C), broadcast over spatial
        ch = n - C
        v = tl.load(t1_ptr + ch)
        tl.store(out_ptr + n * W + w, v, mask=wmask)
    else:
        # region 2: tensor2 channel (n - C - P), broadcast over spatial
        ch = n - C - P
        v = tl.load(t2_ptr + ch)
        tl.store(out_ptr + n * W + w, v, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, C = x.shape[0], x.shape[1]
        spatial = x.shape[2:]
        W = x.shape[2] * x.shape[3]
        P = self.channels - C
        total = self.channels
        out = torch.empty((batch, total, spatial[0], spatial[1]),
                          dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (total, triton.cdiv(W, BLOCK))
        _div_cat_kernel[grid](
            x,
            self.tensor1,
            self.tensor2,
            out,
            C,
            P,
            W,
            self.divisor,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
