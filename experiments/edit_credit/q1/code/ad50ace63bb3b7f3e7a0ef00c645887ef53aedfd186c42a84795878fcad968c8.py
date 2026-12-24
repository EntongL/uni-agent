import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(
    x_ptr, out_ptr,
    H, W, C,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Program (b, h) handles one row of W columns along the C axis.
    b = tl.program_id(0)
    h = tl.program_id(1)

    HW = H * W
    col = tl.arange(0, BLOCK_W)          # w in [0, W)
    cmask = col < W
    c64 = col.to(tl.int64)

    cc = tl.arange(0, BLOCK_C)           # c in [0, C)
    cmask2 = cc < C
    c64c = cc.to(tl.int64)

    # Input (b, c, h, w): (b*C + c)*HW + h*W + w  -> shape (C, W)
    in_ptrs = (b * C + c64c)[:, None] * HW + h * W + c64[None, :]
    mask2d = cmask2[:, None] & cmask[None, :]
    x = tl.load(in_ptrs, mask=mask2d, other=0.0)

    # torch.mean over dim=1 (C), keepdim -> (W,)
    denom = tl.sum(tl.where(mask2d, 1.0, 0.0), axis=0)
    mean = tl.sum(tl.where(mask2d, x, 0.0), axis=0) / denom

    # F.softmax over dim=1 (C) of the (1, W) mean. For a length-1 axis the
    # single element equals its own max, so exp(mean - max) == 1 and the
    # denominator is the number of valid C entries -> result == 1.0.
    xmax = tl.max(tl.where(mask2d, x, float('-inf')), axis=0)
    e = tl.exp(mean - xmax)                                  # (W,)
    denom_e = tl.sum(tl.where(cmask2, 1.0, 0.0), axis=0) * \
        tl.sum(tl.where(cmask, 1.0, 0.0), axis=0)            # (W,)
    sm = e / denom_e                                         # (W,)

    # Output (b, 1, h, w): (b*H + h)*W + w
    out_ptrs = (b * H + h) * W + c64
    tl.store(out_ptrs, sm, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        out = torch.empty((batch, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(max(1, W))
        BLOCK_C = triton.next_power_of_2(max(1, C))
        _mean_softmax_dim1_kernel[(batch, H)](
            x, out, H, W, C, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
        )
        return out
