import torch
import triton
import triton.language as tl


@triton.jit
def _max_avg_pool_fused_kernel(X, Y,
                               C, H, W,
                               H_OUT, W_OUT, N_OUT,
                               OUT_BLOCK: tl.constexpr):
    # Each program handles one (n, c) output map of N_OUT = H_OUT*W_OUT elements.
    #
    # Operator: F.avg_pool2d(F.max_pool2d(x, 2, 2), 2, 2) on NCHW (standard pooling).
    #   max_pool2d(2,2):  m[i,j] = max over the 2x2 input window at (2i, 2j)
    #   avg_pool2d(2,2):  out[h,k] = mean of {m[i,j]} over i in 2h..2h+1, j in 2k..2k+1
    # The 4 max-pool values used by one avg element are the 2x2 maxima of a 4x4
    # input region, and the 4 2x2 sub-blocks partition the 16 input cells, so the
    # output is exactly the mean of those 4 block-maxima.
    #
    # We load the 4x4 window as a flat [16] tile: row r (r in 0..3) -> in_h = 4*oh + r,
    # col c (c in 0..3) -> in_w = 4*ow + c.  A [1]-shaped row stride lets `oh`
    # broadcast cleanly (avoids the [OUT_BLOCK] x [16] make_shape_compatible error).
    n = tl.program_id(0)
    c = tl.program_id(1)

    IN_CHW = H * W
    Xc = X + n * (IN_CHW * C) + c * IN_CHW
    Yc = Y + n * (N_OUT * C) + c * N_OUT

    r = tl.arange(0, 4)              # [4]  window row
    cc = tl.arange(0, 4)             # [4]  window col
    rs = r * W                       # [4]  flat row stride
    blk = r // 2                     # [4]  2x2 sub-block row index (0 or 1)
    bcol = cc // 2                   # [4]  2x2 sub-block col index (0 or 1)

    for start in tl.range(0, N_OUT, OUT_BLOCK):
        lane = start + tl.arange(0, OUT_BLOCK)
        oh = lane // W_OUT           # [OUT_BLOCK]
        ow = lane % W_OUT            # [OUT_BLOCK]

        base = (4 * oh)[:, None] * W + (4 * ow)[:, None]   # [OUT_BLOCK, 1]
        idx = base + rs[None, :] + cc[None, :]             # [OUT_BLOCK, 16]
        vals = tl.load(Xc + idx)                           # [OUT_BLOCK, 16]

        # 4 block-maxima: max over the 4 cells of each 2x2 sub-block.
        #   bmax[brow,bcol] = max over {r: blk==brow, c: bcol==c} vals[r,c]
        bmax = tl.where(
            blk[:, None] == tl.arange(0, 4)[None, :],
            vals, float("-inf"))                            # [OUT_BLOCK, 16]
        bmax = tl.max(bmax, 1)                              # [OUT_BLOCK, 4]
        bmax = tl.reshape(bmax, (OUT_BLOCK, 2, 2))          # [OUT_BLOCK, 2, 2]
        bsum = tl.sum(bmax, 1)                              # [OUT_BLOCK, 2]
        bsum = tl.sum(bsum, 1)                              # [OUT_BLOCK]
        out = bsum / 4.0                                    # [OUT_BLOCK]
        tl.store(Yc + lane, out)


def _max_avg_pool_fused(x):
    n, c, h, w = x.shape
    h_out = (h // 2) // 2
    w_out = (w // 2) // 2
    n_out = h_out * w_out
    y = torch.empty((n, c, h_out, w_out), device=x.device, dtype=x.dtype)
    OUT_BLOCK = triton.next_power_of_2(n_out)
    _max_avg_pool_fused_kernel[(n, c)](x, y, c, h, w, h_out, w_out, n_out,
                                        OUT_BLOCK=OUT_BLOCK)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _max_avg_pool_fused(x)
