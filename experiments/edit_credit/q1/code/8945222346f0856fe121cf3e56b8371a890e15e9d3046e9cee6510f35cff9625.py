import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference forward):
#   x = F.softmax(x, dim=1)      # softmax over axis 1
#   x = torch.sigmoid(x)         # elementwise logistic
# Reduction axis is dim=1. The Triton kernel reduces a contiguous inner axis of
# length D1 per row (numerically-stable softmax then sigmoid). Host-side layout
# prep guarantees the inner axis is exactly the reference dim=1 elements for any
# rank: rank-2 is already contiguous; higher rank permutes dim=1 to the inner
# contiguous axis, runs the row kernel, then permutes back. Eval contract is 2D.


@triton.jit
def _softmax_sigmoid_inner_kernel(
    xr_ptr,          # *fp : [ROWS, D1] contiguous; inner axis = reduction (dim=1) elems
    xo_ptr,          # *fp : [ROWS, D1] contiguous output, same layout
    D1,              # reduction length (dim=1 extent), runtime scalar
    BLOCK_D1: tl.constexpr,   # power-of-two tile width >= D1
):
    rp = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D1)
    mask = offs < D1

    base_in = rp * D1 + offs
    base_out = rp * D1 + offs

    # masked lanes -> -inf so they never influence max/exp/sum
    xr = tl.load(xr_ptr + base_in, mask=mask, other=float("-inf"))

    mrow = tl.max(xr, 0)
    er = tl.exp(xr - mrow)
    srow = tl.sum(er, 0)
    srow = tl.where(srow == 0.0, 1.0, srow)
    sm = er / srow                       # softmax row, values in (0,1]

    sig = tl.sigmoid(sm)                 # stable logistic; sm bounded in (0,1]

    tl.store(xo_ptr + base_out, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        nd = len(shp)
        D1 = int(shp[1])

        # ---- build contiguous working view whose inner axis == dim=1 elems ----
        if nd == 2:
            work_x = x.view(x.shape[0], D1)          # inner contiguous == dim=1
            inverse = "direct2d"
            out_work_shape = (int(x.shape[0]), D1)
        else:
            front = int(shp[0])
            trail = list(shp[2:])
            xr = x.view(front, D1, *trail)           # [front, D1, *trail]
            # gather trail into one axis adjacent to front: [front, back, D1]
            xr = xr.reshape(front, D1, -1).permute(0, 2, 1)
            work_x = xr.contiguous()                 # [front, back, D1], D1 inner
            inverse = ("restore", front, tuple(int(t) for t in trail))
            out_work_shape = tuple(work_x.shape)     # (front, back, D1)

        out_work = torch.empty(out_work_shape, dtype=x.dtype, device=x.device)
        Rw = int(out_work.shape[0] * out_work.shape[1])
        Rw2d_in = work_x.view(-1, D1)
        Rw2d_out = out_work.view(-1, D1)

        BLOCK_D1 = max(16, triton.next_power_of_2(D1))
        _softmax_sigmoid_inner_kernel[(Rw,)](Rw2d_in, Rw2d_out, D1, BLOCK_D1=BLOCK_D1)

        # ---- inverse layout map back to reference shape ----
        if nd == 2:
            return out_work
        o = out_work.permute(0, 2, 1)                # [front, D1, back]
        o = o.reshape(int(shp[0]), D1, *trail).contiguous()
        return o.view(shp)
