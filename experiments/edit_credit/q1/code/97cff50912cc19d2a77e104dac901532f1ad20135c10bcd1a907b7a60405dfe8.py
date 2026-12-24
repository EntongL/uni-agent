import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(
    x_ptr, out_ptr,
    H, W, C,
    BLOCK_C: tl.constexpr,
):
    # Program (b, h) handles one row of W output columns.  For each w it reduces
    # the C slice at (b, :, h, w): torch.mean over dim=1 (C) then F.softmax over
    # dim=1 (C).  The C values form a 1D strided run in c (stride HW), so the
    # per-w C-tile is a supported 1D pointer tile.
    #
    # The reference mean keeps dim=1 with size 1, so the subsequent F.softmax
    # runs over that size-1 dim and is degenerate: the single entry always
    # normalises to 1.0.  We still compute the mean in Triton and form the
    # softmax explicitly as exp(m - m) / exp(m - m) == 1.0 for any scalar m.
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    HW = (H * W).to(tl.int64)
    c = tl.arange(0, BLOCK_C).to(tl.int64)
    cmask = tl.arange(0, BLOCK_C) < C

    for w in tl.range(W):
        # x[b, c, h, w] : base = b * C * HW + h * W + w, stride along c is HW
        base = (b * C + 0) * HW + h * W + w
        x = tl.load(x_ptr + base + c * HW, mask=cmask, other=0.0)

        denom = tl.sum(tl.where(cmask, 1.0, 0.0), axis=0)
        m = tl.sum(tl.where(cmask, x, 0.0), axis=0) / denom

        # softmax over a size-1 slice: exp(m - m) / exp(m - m) == 1.0 for any m
        out = tl.exp(m - m) / tl.exp(m - m)

        # out[b, 0, h, w] : base = b * HW + h * W + w
        out_off = (b * 1 + 0) * HW + h * W + w
        tl.store(out_ptr + out_off, out)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        out = torch.empty((batch, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(C)
        _mean_softmax_dim1_kernel[(batch, H)](
            x, out, H, W, C, BLOCK_C=BLOCK_C,
        )
        return out
