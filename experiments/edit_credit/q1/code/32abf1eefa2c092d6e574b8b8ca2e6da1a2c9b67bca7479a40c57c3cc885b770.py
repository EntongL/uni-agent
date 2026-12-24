import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_avgpool_kernel(
    X, IDX, OUT,
    C, W, HW,
    BR: tl.constexpr, BW: tl.constexpr,
):
    # Grid (B*C, NH, NW); one program per output pixel (b, c, i, j).
    # gather dim == height (H == HW == num_features). AdaptiveAvgPool2d:
    #   out[b, c, i, j] = mean over the i-th band of h of x[b, c, gather(h), j]
    #   band(i) = [i*BR, (i+1)*BR), BR = H // NH ; gather(h) = h * W.
    # Flat (B,C,H,W) offsets: x = (b*HW + c*HW + h)*W + j
    #                         i = (b*HW + c*HW + h)*W + j   (values in [0, W))
    bc = tl.program_id(0)
    b = bc // C
    c = bc % C
    i = tl.program_id(1)
    j = tl.program_id(2)

    hw0 = b * HW + c * HW
    m = tl.arange(0, BW)
    mvalid = m < W
    m0 = tl.where(mvalid, m, 0)
    idx0 = (hw0 + i * BR) * W + j
    g = tl.load(IDX + idx0 + m0)                      # gather index per pooled width m
    g = tl.where(mvalid, g, 0).to(tl.int32)
    xs = X + (hw0 + i * BR) * W + g                   # 1D gather -> (BW,)
    xv = tl.load(xs, mask=mvalid, other=0.0)          # (BW,)
    acc = tl.sum(xv, 0) / BR                          # scalar average over the H//NH band
    tl.store(OUT + (b * HW + c * HW + i) * W + j, acc)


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
        BR = H // NH
        BW = triton.next_power_of_2(W)
        out = torch.empty((B, C, NH, NW), device=x.device, dtype=x.dtype)
        grid = (B * C, NH, NW)
        _gather_avgpool_kernel[grid](
            x, indices, out,
            C, W, HW,
            BR=BR, BW=BW,
        )
        return out
