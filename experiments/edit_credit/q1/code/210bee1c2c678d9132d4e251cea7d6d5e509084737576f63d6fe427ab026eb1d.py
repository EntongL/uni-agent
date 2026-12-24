import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_gather_pool_kernel(
    Xp, Idx, Op,
    B, C, H, W,
    OH, OW,
    BW,
):
    # Canonical layout:
    #   x       : (B, C, H, W)
    #   indices : (B, C, NCOL, W)   gathered along dim 2 (NCOL feature rows)
    #   out     : (B, C, OH, OW)
    # AdaptiveAvgPool2d over H,W; the gathered feature dim is the reduce dim.
    # pid_co : (c * OH + oc)   ;  pid_o : output column o
    pid_co = tl.program_id(0)
    o = tl.program_id(1)

    oc = pid_co % OH
    c = pid_co // OH

    # output column o spans input columns [o*BW, (o+1)*BW)
    j = o // BW
    r = o - j * BW

    h_lo = (H * oc) // OH
    h_hi = (H * (oc + 1)) // OH
    w_lo = (W * j) // OW
    w_hi = (W * (j + 1)) // OW

    n = 0
    for b in tl.range(B):
        s = 0.0
        for i in tl.range(h_hi - h_lo):
            h = h_lo + i
            xbase = ((b * C + c) * H + h) * W + w_lo
            for nf in tl.range(C):            # loop over the NCOL feature rows
                idx = tl.load(Idx + (((b * C + c) * C + nf) * W) + (w_lo + r))
                v = tl.load(Xp + xbase + idx)
                s += v
                n += 1
        res = s / n
        tl.store(Op + ((b * C + c) * OH + oc) * OW + o, res)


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
        NCOL = indices.shape[2]
        OH, OW = self.pool_output_size
        BW = (W + OW - 1) // OW

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (C * OH, OW)
        _fused_gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, OH, OW, BW,
        )
        return out
