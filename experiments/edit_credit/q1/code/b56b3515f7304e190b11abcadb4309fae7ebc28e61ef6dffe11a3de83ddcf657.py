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
    # This Ascend build mis-compiles 2-D pointer arithmetic / [:, None] broadcasting,
    # so the whole reduction is done in 1-D.  For every window cell (flat 0..15) we
    # update 4 running maxima with plain scalar comparisons over the 16 cells, then
    # tl.sum the 4 maxima.  Each op is either a full [16] reduction or an elementwise
    # op between matching [16] tensors -- no slicing, reshape, or broadcast.
    n = tl.program_id(0)
    c = tl.program_id(1)

    IN_CHW = H * W
    Xc = X + n * (IN_CHW * C) + c * IN_CHW
    Yc = Y + n * (N_OUT * C) + c * N_OUT

    neg_inf = float("-inf")

    for start in tl.range(0, N_OUT, OUT_BLOCK):
        lane = start + tl.arange(0, OUT_BLOCK)
        oh = lane // W_OUT           # [OUT_BLOCK]
        ow = lane % W_OUT            # [OUT_BLOCK]
        base = (4 * oh) * W + 4 * ow  # [OUT_BLOCK]

        # 16 window cells: in_h = 4*oh + i//4, in_w = 4*ow + i%4  (i in 0..15)
        x0  = tl.load(Xc + base + 0 * W + 0)   # (li=0,lj=0)
        x1  = tl.load(Xc + base + 0 * W + 1)   # (li=0,lj=1)
        x2  = tl.load(Xc + base + 0 * W + 2)   # (li=0,lj=2)
        x3  = tl.load(Xc + base + 0 * W + 3)   # (li=0,lj=3)
        x4  = tl.load(Xc + base + 1 * W + 0)   # (li=1,lj=0)
        x5  = tl.load(Xc + base + 1 * W + 1)   # (li=1,lj=1)
        x6  = tl.load(Xc + base + 1 * W + 2)   # (li=1,lj=2)
        x7  = tl.load(Xc + base + 1 * W + 3)   # (li=1,lj=3)
        x8  = tl.load(Xc + base + 2 * W + 0)   # (li=2,lj=0)
        x9  = tl.load(Xc + base + 2 * W + 1)   # (li=2,lj=1)
        x10 = tl.load(Xc + base + 2 * W + 2)   # (li=2,lj=2)
        x11 = tl.load(Xc + base + 2 * W + 3)   # (li=2,lj=3)
        x12 = tl.load(Xc + base + 3 * W + 0)   # (li=3,lj=0)
        x13 = tl.load(Xc + base + 3 * W + 1)   # (li=3,lj=1)
        x14 = tl.load(Xc + base + 3 * W + 2)   # (li=3,lj=2)
        x15 = tl.load(Xc + base + 3 * W + 3)   # (li=3,lj=3)

        # 2x2 block maxima (each block = 4 cells).
        b00 = tl.max(x0, tl.max(x1, tl.max(x4, x5)))      # top-left
        b01 = tl.max(x2, tl.max(x3, tl.max(x6, x7)))      # top-right
        b10 = tl.max(x8, tl.max(x9, tl.max(x12, x13)))    # bottom-left
        b11 = tl.max(x10, tl.max(x11, tl.max(x14, x15)))  # bottom-right

        out = (b00 + b01 + b10 + b11) * 0.25              # [OUT_BLOCK]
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
