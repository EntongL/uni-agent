import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    Xp, Idx, Op,
    B, C, H, W,
    OH, OW,
    BW,
    NCOL,
):
    # gather along dim 2 over the NCOL=num_features feature rows, then
    # AdaptiveAvgPool2d((OH,OW)) over the spatial (H,W).
    #   x       : (B, C, H, W)
    #   indices : (B, C, NCOL, W)   idx in [0, W)   (NCOL == num_features)
    #   out     : (B, C, OH, OW)
    # One program per output cell (b, c, oc, o); mean over (feature rows f,
    # spatial rows h_lo..h_hi, spatial cols w_lo..w_hi) of
    #   x[b, c, h_lo+i, indices[b, c, f, w_lo+k]]
    pid_bco = tl.program_id(0)   # b * C + c
    pid_oc  = tl.program_id(1)   # oc * OW + o

    oc = pid_oc // OW
    o  = pid_oc - oc * OW

    h_lo = (H * oc) // OH
    h_hi = (H * (oc + 1)) // OH
    j = o // BW
    w_lo = (W * j) // OW
    w_hi = (W * (j + 1)) // OW

    # x spatial base (b, c, h_lo, w_lo); indices base (b, c, f=0, w_lo)
    xbase = (pid_bco * H + h_lo) * W + w_lo
    ibase = (pid_bco * NCOL) * W + w_lo

    s = 0.0
    n = 0
    for f in tl.range(NCOL):
        ib = ibase + f * W
        for i in tl.range(h_hi - h_lo):
            xrow = xbase + i * W
            for k in tl.range(w_hi - w_lo):
                idx = tl.load(Idx + ib + k)          # indices[b,c,f, w_lo+k]
                v = tl.load(Xp + xrow + idx)         # x[b,c, h_lo+i, idx]
                s += v
                n += 1
    res = s / n
    tl.store(Op + (pid_bco * OH + oc) * OW + o, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        B, C, H, W = x.shape
        NCOL = self.num_features
        OH, OW = self.pool_output_size
        BW = (W + OW - 1) // OW

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (B * C, OH * OW)
        _gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, OH, OW, BW, NCOL,
        )
        return out
