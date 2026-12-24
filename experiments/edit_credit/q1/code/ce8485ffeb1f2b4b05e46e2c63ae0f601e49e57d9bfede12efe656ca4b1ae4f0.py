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
    # The 4x4 window is read as a flat [16] tile (position lo -> row li=lo//4,
    # col lj=lo%4).  Each 2x2 sub-block is selected by a row-range test (li<2 vs
    # li>=2) combined with a col-range test (lj<2 vs lj>=2); every window row holds
    # both col sub-blocks, so each selected set is non-empty and the block-maximum
    # is a plain tl.max over the 16-tile axis.  Only tl.max over a 1-D tile axis and
    # elementwise ops on [OUT_BLOCK] tensors are used (no slicing, reshape, [:, None]
    # broadcast, or scalar max), all of which this build supports.
    n = tl.program_id(0)
    c = tl.program_id(1)

    IN_CHW = H * W
    Xc = X + n * (IN_CHW * C) + c * IN_CHW
    Yc = Y + n * (N_OUT * C) + c * N_OUT

    lo = tl.arange(0, 16)
    li = lo // 4            # [16] window row 0..3
    lj = lo % 4             # [16] window col 0..3
    neg_inf = float("-inf")

    for start in tl.range(0, N_OUT, OUT_BLOCK):
        lane = start + tl.arange(0, OUT_BLOCK)
        oh = lane // W_OUT           # [OUT_BLOCK]
        ow = lane % W_OUT            # [OUT_BLOCK]

        base = (4 * oh) * W + 4 * ow  # [OUT_BLOCK]
        idx = base[:, None] + li * W + lj   # [OUT_BLOCK, 16]  flat 4x4 window
        v = tl.load(Xc + idx)                  # [OUT_BLOCK, 16]

        # 2x2 sub-blocks: top rows (li<2) / bottom rows (li>=2) x left cols (lj<2) / right cols (lj>=2).
        b00 = tl.max(tl.where((li < 2) & (lj < 2), v, neg_inf), 1)
        b01 = tl.max(tl.where((li < 2) & (lj >= 2), v, neg_inf), 1)
        b10 = tl.max(tl.where((li >= 2) & (lj < 2), v, neg_inf), 1)
        b11 = tl.max(tl.where((li >= 2) & (lj >= 2), v, neg_inf), 1)

        out = (b00 + b01 + b10 + b11) * 0.25   # [OUT_BLOCK]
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
