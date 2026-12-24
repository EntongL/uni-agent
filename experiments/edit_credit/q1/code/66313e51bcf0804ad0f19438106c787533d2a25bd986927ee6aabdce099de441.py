import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_kernel(X, OUT,
                         B, C, HW,
                         TILE_C: tl.constexpr, TILE_HW: tl.constexpr):
    # Per (b, hw_tile): load the [TILE_C, TILE_HW] block of x for all c in the tile,
    # mean over dim=1 (c) -> m[c, hw] (broadcast of per-hw column mean across c rows),
    # then softmax over dim=1 (c) of m -> out[c, hw].
    b = tl.program_id(0)
    hw_blk = tl.program_id(1)

    c_off = tl.arange(0, TILE_C)
    hw_off = hw_blk * TILE_HW + tl.arange(0, TILE_HW)

    # x[b, c, hw] -> ptrs [TILE_C, TILE_HW]
    x_ptrs = X + (b * C + c_off[:, None]) * HW + hw_off[None, :]
    cmask = c_off[:, None] < C
    blk = tl.load(x_ptrs, mask=cmask, other=0.0)  # [TILE_C, TILE_HW]

    # mean over dim=1 (c): column mean over the valid c rows -> [TILE_HW]
    colsum = tl.sum(blk, 0)                 # [TILE_HW]
    cvalid = tl.sum(tl.where(c_off < C, 1.0, 0.0))  # scalar = C
    colmean = colsum / cvalid               # [TILE_HW]

    # m[c, hw] = colmean broadcast across c rows (mean-over-dim1 keepdim semantics:
    # every c row of the kept dim equals the single reduced value).
    m = tl.broadcast_to(colmean[None, :], (TILE_C, TILE_HW))  # [TILE_C, TILE_HW]

    # softmax over dim=1 (c) of m: max over c rows, exp, sum over c rows, divide.
    mx = tl.max(m, 0)                        # [TILE_HW]
    em = tl.exp(m - mx[None, :])             # [TILE_C, TILE_HW]
    em = tl.where(cmask, em, 0.0)
    ssum = tl.sum(em, 0)                     # [TILE_HW]
    outv = em / ssum[None, :]                # [TILE_C, TILE_HW]

    o_ptrs = OUT + (b * C + c_off[:, None]) * HW + hw_off[None, :]
    tl.store(o_ptrs, outv, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        orig_shape = x.shape
        nd = x.dim()
        B = x.shape[0]
        C = x.shape[1]
        HW = 1
        for i in range(2, nd):
            HW *= x.shape[i]
        x3 = x.reshape(B, C, HW)
        out = torch.empty((B, C, HW), dtype=torch.float32, device=x.device)

        TILE_HW = 32
        TILE_C = triton.next_power_of_2(max(1, C))
        grid = (B, triton.cdiv(HW, TILE_HW))
        _mean_softmax_kernel[grid](x3, out, B, C, HW,
                                   TILE_C=TILE_C, TILE_HW=TILE_HW)

        out = out.to(x.dtype)
        return out.reshape(orig_shape)


def get_inputs():
    return [torch.randn(128, 1, 32, 32)]


def get_init_inputs():
    return [10]
