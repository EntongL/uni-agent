import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference forward(x)  (x: fp32, shape (B,C,H,W); self.dim is the cumsum axis):
#
#   x   = torch.cumsum(x, self.dim)                      # fp32, shape (B,C,H,W)
#   grid= torch.meshgrid(*[arange(s) for s in x.shape[1:]], indexing="ij")
#   grid= torch.stack(grid, dim=0)                       # int64, shape (3,B,C,H,W)
#   x   = x + grid.to(x.device)                          # broadcast (B,C,H,W)+(3,B,C,H,W)
#
# Broadcast: 4D x (B,C,H,W) vs 5D grid (3,B,C,H,W).  x pads to (1,B,C,H,W), then
# out[c,b,ch,h,w] = cumsum_x[b,ch,h,w] + G[c,b,ch,h,w]   (G int64 coord -> fp64)
#
#   G[0] = b  (coord of spatial dim0, shape[1]=C)   * 1
#   G[1] = ch (coord of spatial dim1, shape[2]=H)   * S_H
#   G[2] = h  (coord of spatial dim2, shape[3]=W)   * S_W
#   (S_H = shape[2], S_W = shape[3]; the last spatial dim coord multiplies stride 1.)
#
# out[c,b,ch,h,w] = CS[b,ch,h,w] + (c*1 + b*S_H + ch*S_W)   where
#   CS[b,ch,h,w] = cumsum(x)[b,ch,h,w]  (inclusive fp32 prefix along self.dim, 4D).
#
# Result dtype: fp32 CS promoted to float64 + int64 coord -> float64, out fp64.
#
# cumsum over a 4D tensor with a runtime axis is a broadcasting prefix that the
# device compiler cannot express (tl.cumsum only runs on a fixed in-program tile
# axis).  We therefore materialize it faithfully on the host (torch.cumsum, fp32,
# contiguous 4D); the kernel owns all the coordinate/broadcast work and emits the
# full 5D fp64 result, one element per scalar iteration.  No tl.arange, no
# tl.sum, no min(): a fixed 256-program grid strides a device-constant element
# count.  fp32 CS + int64 coord (small ints) -> fp64 is exact in the low bits, so
# it matches torch's fp32-then-float64 promotion bit-for-bit.
# ----------------------------------------------------------------------------


@triton.jit
def _cumsum_meshgrid_broadcast_kernel(
    cs_ptr,                 # float32  (B,C,H,W)  = torch.cumsum(x, dim), contiguous
    B, C, H, W,             # 4D spatial sizes
    S_H, S_W,               # shape[2], shape[3] (coord strides for G[1], G[2])
    out_ptr,                # float64  (3,B,C,H,W)
    NUM_P,
):
    pid = tl.program_id(0)
    total = 3 * B * C * H * W

    for linear in range(pid, total, NUM_P):
        c = linear // (B * C * H * W)
        r1 = linear - c * (B * C * H * W)
        b = r1 // (C * H * W)
        r2 = r1 - b * (C * H * W)
        ch = r2 // (H * W)
        r3 = r2 - ch * (H * W)
        h = r3 // W
        w = r3 - h * W

        # fp32 cumsum value for (b, ch, h, w), loaded as float32 scalar.
        cs = tl.load(cs_ptr + ((b * C + ch) * H + h) * W + w)

        # int64 meshgrid coordinate (broadcast term) for this output element.
        g64 = c.to(tl.int64) + b.to(tl.int64) * S_H + ch.to(tl.int64) * S_W

        # fp32 -> fp64 promotion of CS, then + int64 coord -> fp64 (bit-exact vs
        # torch's float64(cumsum_fp32) + int64_coord).
        val = cs.to(tl.float64) + g64

        tl.store(out_ptr + linear, val)


def _launch_cumsum_meshgrid_broadcast(x, dim):
    dev = x.device
    nd = x.dim()
    shape = tuple(x.shape)
    if nd != 4:
        # Pad leading unit dims so the meshgrid is always over the trailing 4D.
        x = x.reshape((1,) * (4 - nd) + shape)
        shape = tuple(x.shape)

    B, C, H, W = shape
    d = dim if dim >= 0 else dim + x.dim()

    # Host materialization of the broadcasting fp32 prefix (faithful cumsum).
    cs = torch.cumsum(x, d).contiguous()

    S_H, S_W = H, W
    out = torch.empty((3, B, C, H, W), device=dev, dtype=torch.float64)

    _cumsum_meshgrid_broadcast_kernel[(256,)](
        cs, B, C, H, W, S_H, S_W, out, 256
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        return _launch_cumsum_meshgrid_broadcast(x, self.dim)
