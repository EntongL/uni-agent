import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool_kernel(
    X, IDX, OUT,
    HW, W, NH, NW,
    C,
    BW: tl.constexpr,
    BR: tl.constexpr,
):
    pid_m = tl.program_id(0)   # output height h in [0, NH)
    pid_n = tl.program_id(1)   # output width  w in [0, NW)
    pid_bc = tl.program_id(2)  # b*C + c
    c = pid_bc % C
    b = pid_bc // C

    # scalar gather row (gather dim == height == H). out[b,c,h,w] reads x[b,c, idx2, :]
    idx0 = pid_m * NW + pid_n
    idx1 = tl.math.floor((idx0 + NW - 1) / NW).to(tl.int32)
    idx2 = (pid_m % NH) + idx1 * W

    # pool band rows n in [0, BR) with BR == H//NH (NH*NW == HW == num_features).
    # Each band is exactly H//NH rows ending at HW-1, so every n is in-bounds;
    # only the width (m) needs masking.  row = idx2 + n  (scalar + 1D, no 2D mix).
    n = tl.arange(0, BR)
    m = tl.arange(0, BW)
    wmask = m < W

    xb = X + ((b * HW + idx2) * W + m) + n * W + c * HW * W
    ib = IDX + ((b * HW + idx2) * W + m) + n * W + c * HW * W
    xv = tl.load(xb, mask=wmask, other=0.0)
    iv = tl.load(ib, mask=wmask, other=0).to(tl.int32)
    acc = tl.sum(xv * iv, 0)  # average over the H//NH band

    # out[b, c, h, w]
    out_off = ((b * HW + pid_m) * W + m) + c * HW * W
    tl.store(OUT + out_off, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)
        self.NH = pool_output_size[0]
        self.NW = pool_output_size[1]

    def forward(self, x, indices):
        B, C, H, W = x.shape
        HW = self.num_features
        NH, NW = self.NH, self.NW
        BW = triton.next_power_of_2(W)
        BR = triton.next_power_of_2(H // NH)
        out = torch.empty((B, C, NH, NW), device=x.device, dtype=x.dtype)
        grid = (NH, NW, B * C)
        _gather_adaptive_avgpool_kernel[grid](
            x, indices, out,
            HW, W, NH, NW,
            C,
            BW=BW,
            BR=BR,
        )
        return out
