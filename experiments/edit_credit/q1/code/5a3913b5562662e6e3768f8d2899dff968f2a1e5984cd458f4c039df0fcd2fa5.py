import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, Bias, Out,
                           B, C, H, W,
                           BM: tl.constexpr, BN: tl.constexpr):
    # X/Out: contiguous (B, C, H, W).  Each program handles one (b, c) matrix row-tile.
    # triu keeps element (h, w) when w >= h (upper triangle of the (H, W) matrix);
    # below the diagonal the value is 0.
    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2))).
    # bias is broadcast over (h, w) via a (1, 1) tile load that broadcasts to (BM, BN).
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    h0 = rem % H

    w0 = tl.arange(0, BN)
    h_rows = h0 + tl.arange(0, BM)
    mask = (h_rows[:, None] < H) & (w0[None, :] < W)
    base = ((b * C + c) * H + h_rows[:, None]) * W + w0[None, :]

    xv = tl.load(X + base, mask=mask, other=0.0)

    # 2D upper-triangular mask using exact row indices h = h0 + arange
    triu_mask = (w0[None, :] >= (h0 + tl.arange(0, BM))[:, None])
    xv = tl.where(triu_mask & mask, xv, 0.0)

    xg = 0.5 * xv * (1.0 + tl.erf(xv * 0.7071067811865476))

    # bias broadcast: (1, 1) tile -> (BM, BN)
    br = tl.arange(0, 1)
    biasv = tl.load(Bias + br[:, None] + br[None, :])
    out = xg + biasv

    tl.store(Out + base, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BM = 32
        BN = 32
        h_tiles = (H + BM - 1) // BM
        grid = (B * C * h_tiles,)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, B, C, H, W, BM=BM, BN=BN)
        return [out]
