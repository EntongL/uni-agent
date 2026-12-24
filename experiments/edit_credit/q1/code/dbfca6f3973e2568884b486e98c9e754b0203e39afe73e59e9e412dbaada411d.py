import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:
#   y   = torch.gather(x, 2, indices)
#   out = AdaptiveAvgPool2d((oH, oW))(y)
#
# x has shape (B, C, H, W).  index has shape (B, C, F, W).
# torch.gather(x, dim=2, index): index[b,c,f,j] indexes dim-2 (the H/row axis of x,
# size H); the last dim is preserved, so the output column is j itself:
#   y[b, c, f, j] = x[b, c, index[b, c, f, j], j]        (index values are in [0, H))
#
# y has shape (B, C, F, W).  AdaptiveAvgPool2d over spatial (F, W) -> (oH, oW):
#   out[b, c, r, s] = mean over f in rb(r), j in cb(s) of y[b, c, f, j]
#   rb(r) = contiguous f in [ r*F//oH , (r+1)*F//oH )
#   cb(s) = contiguous j in [ s*W//oW , (s+1)*W//oW )
#
# Layout (row-major):
#   x  : x[b,c,i,j]  at  ((b*C+c)*H + i)*W + j     (i in [0,H))
#   idx: idx[b,c,f,j] at ((b*C+c)*F + f)*W + j     (f in [0,F))
#   out: out[b,c,r,s] at ((b*C+c)*oH + r)*oW + s
#
# Grid uses only program_id(0), (1), (2). bf (rowblock of f) and bj (colblock of j)
# are 2D tile axes; we gather x (row = index, col = j) and reduce with tl.sum.


@triton.jit
def _gather_adaptive_avgpool_kernel(
    X_ptr, IDX_ptr, OUT_ptr,
    C, H, F, W, oH, oW, inv_div,
    BF: tl.constexpr,   # tile over f within rowblock (== next_pow2(F//oH))
    BJ: tl.constexpr,   # tile over j within colblock (== next_pow2(W//oW))
):
    pid_bc = tl.program_id(0)   # b*C + c
    pid_r  = tl.program_id(1)   # r in [0, oH)
    pid_s  = tl.program_id(2)   # s in [0, oW)

    b = pid_bc // C
    c = pid_bc % C

    fspan = F // oH
    jspan = W // oW
    fbase = pid_r * fspan
    jbase = pid_s * jspan

    bf = tl.arange(0, BF)
    bj = tl.arange(0, BJ)
    fmask = bf < fspan
    jmask = bj < jspan

    f = fbase + bf                      # (BF,) gather "f" index (row of index tensor)
    j = jbase + bj                      # (BJ,) preserved output column index

    cidx = (b * C + c) * F * W          # index tensor channel base
    cx   = (b * C + c) * H * W          # x channel base

    # index[b,c,f,j] -> row index into x's H axis
    idx = tl.load(IDX_ptr + cidx + f[:, None] * W + j[None, :],
                  mask=fmask[:, None] & jmask[None, :], other=0)        # (BF, BJ)
    idxc = tl.where(jmask[None, :], idx, 0)
    idxc = tl.where(fmask[:, None], idxc, 0)

    # y[b,c,f,j] = x[b,c, idx, j]   (x row = idx in [0,H), col = j)
    yv = tl.load(X_ptr + cx + idxc * W + j[None, :],
                 mask=fmask[:, None] & jmask[None, :], other=0.0)       # (BF, BJ)

    s = tl.sum(tl.where(fmask[:, None] & jmask[None, :], yv, 0.0))      # scalar
    out_val = s * inv_div

    out_offs = ((b * C + c) * oH + pid_r) * oW + pid_s
    tl.store(OUT_ptr + out_offs, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)
        self.oh_out, self.ow_out = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        oH, oW = self.oh_out, self.ow_out
        x = x.contiguous()
        idx = indices.contiguous()
        out = torch.empty((B, C, oH, oW), dtype=x.dtype, device=x.device)

        fspan = F // oH
        jspan = W // oW
        BF = triton.next_power_of_2(max(1, fspan))
        BJ = triton.next_power_of_2(max(1, jspan))
        inv_div = 1.0 / (float(fspan) * float(jspan))

        grid = (B * C, oH, oW)
        _gather_adaptive_avgpool_kernel[grid](
            x, idx, out,
            C, H, F, W, oH, oW, inv_div,
            BF=BF, BJ=BJ,
        )
        return out
