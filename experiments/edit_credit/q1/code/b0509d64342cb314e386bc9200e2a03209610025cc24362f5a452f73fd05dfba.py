import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused row-wise softmax (over the contiguous inner axis of length D1) followed
# by elementwise sigmoid. One program per row; the row is a contiguous span.
@triton.jit
def _softsig_row_kernel(XR_ptr, OR_ptr, D1, BLOCK_D1: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D1)
    mask = offs < D1
    base = r * D1
    xd = tl.load(XR_ptr + base + offs, mask=mask, other=float('-inf'))
    mx = tl.max(xd, axis=0)
    # guard the all -inf (empty row) degenerate: not reachable for D1>=1 real data
    ex = tl.exp(xd - mx)
    ssum = tl.sum(ex, axis=0)
    smv = ex / ssum
    sigv = tl.sigmoid(smv)
    tl.store(OR_ptr + base + offs, sigv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dt = x.dtype
        orig_shape = list(x.shape)
        nd = x.dim()

        if nd <= 1:
            # dim=1 softmax undefined for <2D; fall back to a faithful torch path
            # only for this unreachable-by-spec degenerate guard.
            import torch.nn.functional as F
            return torch.sigmoid(F.softmax(x, dim=0 if nd == 1 else 1)) if nd == 1 else x

        # Bring original dim 1 to the innermost (last) contiguous axis.
        moved = x.movedim(1, -1)              # shape: (d0, d2, ..., dk, d1)
        moved_c = moved.contiguous()
        d1 = int(orig_shape[1])
        lead_shape = [int(orig_shape[i]) for i in list(range(0, 1)) + list(range(2, nd))]
        leading_numel = moved_c.numel() // d1
        xr2d = moved_c.reshape(leading_numel, d1)
        out2d = torch.empty_like(xr2d)

        R = int(leading_numel)
        BLOCK_D1 = int(triton.next_power_of_2(d1))
        if R > 0 and d1 > 0:
            _softsig_row_kernel[(R,)](xr2d, out2d, d1, BLOCK_D1=BLOCK_D1)

        # Reshape to moved layout then move last axis back to position 1.
        moved_back_shape = lead_shape + [d1]
        o_nd = out2d.reshape(moved_back_shape).movedim(-1, 1).contiguous()
        return o_nd.to(dt)
