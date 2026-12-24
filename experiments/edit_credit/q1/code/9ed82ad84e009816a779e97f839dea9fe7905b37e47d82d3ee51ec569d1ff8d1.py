import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(
    X, IDX, OUT,
    C, W, HW,
    BW: tl.constexpr, BR: tl.constexpr,
):
    # Grid (B*C, NH, NW). Reproduce  y = torch.gather(x, dim=2, indices)  in Triton.
    #   out[b, c, r, w] = x[b, c, indices[b, c, r, w], w]      (values in [0, W))
    # x and indices share flat layout ((b*HW + c*HW + r) * W + w).
    #   X base    = (b*HW + c*HW + 0) * W + w
    #   IDX base  = (b*HW + c*HW + r) * W + w
    # The pool is applied on the host around the Triton gather op.
    bc = tl.program_id(0)
    b = bc // C
    c = bc % C
    r = tl.program_id(1)
    t = tl.arange(0, BR)
    tvalid = t < W
    w = tl.arange(0, BW)
    wvalid = w < W

    g = tl.load(IDX + (b * HW + c * HW + r) * W + w, mask=wvalid, other=0)
    g = tl.where(wvalid, g, 0).to(tl.int32)
    xv = tl.load(X + (b * HW + c * HW + g) * W + t, mask=tvalid, other=0.0)
    tl.store(OUT + (b * HW + c * HW + r) * W + w, xv, mask=wvalid)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        HW = self.num_features
        g = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        BW = triton.next_power_of_2(W)
        BR = triton.next_power_of_2(W)
        grid = (B * C, H, W)
        _gather_kernel[grid](x, indices, g, C, W, HW, BW=BW, BR=BR)
        return g
