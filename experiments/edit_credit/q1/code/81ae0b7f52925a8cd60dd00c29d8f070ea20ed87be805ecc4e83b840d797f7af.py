import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         NCHW,
                         C,
                         H,
                         W,
                         TILE: tl.constexpr,
                         ):
    """Softmax along the C (dim=1) axis after elementwise tanh.

    X has shape [N, C, H, W]. C is the reduction (innermost) axis, so each
    (n, h, w) group of C contiguous elements forms one softmax row.
    Each program handles one row; the C values are a contiguous run of size C
    (C <= TILE) so they fit in a single load.
    """
    pid = tl.program_id(0)
    # Map linear row index -> (n, h, w)
    # row = n * (H*W) + h * W + w
    hw = H * W
    n = pid // hw
    rem = pid - n * hw
    h = rem // W
    w = rem - h * W

    base = n * NCHW + h * W + w          # X offset of the first c of this row
    offs = tl.arange(0, TILE)
    mask = offs < C

    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    t = tl.math.tanh(x)

    m = tl.max(t, 0)
    e = tl.exp(t - m)
    s = tl.sum(e, 0)
    out = e / s
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        NCHW = C * H * W
        out = torch.empty_like(x)

        # Each program handles one (n, h, w) row of C elements.
        rows = N * H * W
        TILE = max(triton.next_power_of_2(int(C)), 2)
        grid = (rows,)
        _tanh_softmax_kernel[grid](
            x, out, NCHW, C, H, W, TILE=TILE,
        )
        return out
