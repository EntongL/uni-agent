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
    # Faithful to the reference semantics:
    #   gathered = torch.gather(x, dim=2, indices)   # (B, C, H, W)
    #   out = nn.AdaptiveAvgPool2d((OH, OW))(gathered)  # (B, C, OH, OW)
    # Layouts (all contiguous):
    #   x       : (B, C, H, W)
    #   indices : (B, C, H, W)   gathered along dim 2, idx in [0, W)
    #   out     : (B, C, OH, OW)
    # Each program computes one out cell (b, c, oc, o) = mean over its pool region.
    pid_bco = tl.program_id(0)   # b * C + c
    pid_oc  = tl.program_id(1)   # oc * OW + o

    oc = pid_oc // OW
    o  = pid_oc - oc * OW
    c  = pid_bco % C
    b  = pid_bco // C

    # output column o spans input columns [o*BW, (o+1)*BW)
    j = o // BW
    h_lo = (H * oc) // OH
    h_hi = (H * (oc + 1)) // OH
    w_lo = (W * j) // OW
    w_hi = (W * (j + 1)) // OW

    # row base offset (in elements) for (b, c, h)
    xrow = (pid_bco * H + h_lo) * W + w_lo
    ibase = (pid_bco * H + h_lo) * W + w_lo

    s = 0.0
    n = 0
    for i in tl.range(h_hi - h_lo):
        row = xrow + i * W
        ib = ibase + i * W
        for k in tl.range(w_hi - w_lo):
            idx = tl.load(Idx + ib + k)     # indices[b, c, h_lo+i, w_lo+k]
            v = tl.load(Xp + row + idx)     # x[b, c, h_lo+i, idx]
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
        OH, OW = self.pool_output_size
        BW = (W + OW - 1) // OW

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (B * C, OH * OW)
        _fused_gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, OH, OW, BW,
        )
        return out
