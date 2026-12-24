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
    NCOL,
):
    # pid_bc : (b * OH + oc)   ;  pid_ow : output column o
    pid_bc = tl.program_id(0)
    o = tl.program_id(1)

    oc = pid_bc % OH
    b = pid_bc // OH

    # output column o spans input columns [o*BW, (o+1)*BW)
    j = o // BW
    r = o - j * BW

    h_lo = (H * oc) // OH
    h_hi = (H * (oc + 1)) // OH
    w_lo = (W * j) // OW
    w_hi = (W * (j + 1)) // OW

    s = 0.0
    n = 0
    for c in tl.range(C):
        base = ((b * C + c) * H + h_lo) * W + w_lo
        for i in tl.range(h_hi - h_lo):
            row = base + i * W
            for k in tl.range(w_hi - w_lo):
                idx = tl.load(Idx + (b * C + c) * NCOL + r * W + (w_lo + k))
                v = tl.load(Xp + row + idx)
                s += v
                n += 1
    res = s / n
    tl.store(Op + (b * OH + oc) * OW + o, res)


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
        NCOL = W

        out = torch.empty((B, OH, OW), device=x.device, dtype=x.dtype)

        grid = (B * OH, OW)
        _fused_gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, OH, OW, BW, NCOL,
        )
        return out
