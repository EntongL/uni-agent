import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(src_ptr, dst_ptr, B, C, H, W, R, N,
                      NUM_PROGS: tl.constexpr, BLK: tl.constexpr):
    """relu(x) then 2D lower-triangular (incl. diagonal) over the last two dims
    (h, w) of a contiguous 4D tensor x[B, C, H, W].

    torch.relu is elementwise; torch.tril on the [H, W] view keeps element (h, w)
    iff h >= w, and the leading (B, C) dims are independent planes.  In a single
    flattened index space of length R = B*C*H*W the per-(b,c) offset is
    bc*H*W (stride H*W), and the (h, w) offset is h*W + w (strides W and 1), so
        linear(b,c,h,w) = (b*C + c)*H*W + h*W + w.
    Hence h = (li - bc*H*W) // W and w = (li - bc*H*W) % W.

    One program owns a flat tile of BLK elements.  The relu/tril decision depends
    only on (h, w), computed once per element; relu is folded in as the positive
    part and the zeroed region as a constant 0, so there is no runtime branch and
    no mask.  A fixed grid of NUM_PROGS programs is looped over with a runtime
    step (R is not constexpr, so the tile count cannot be constexpr-folded).
    """
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    for start in range(0, R, NUM_PROGS * BLK):
        li = start + offs
        m = li < R
        bc = li // (H * W)
        hw = li - bc * (H * W)
        h = hw // W
        w = hw - h * W
        keep = (h >= w) & m
        x = tl.load(src_ptr + li, mask=m, other=0.0)
        y = tl.where(keep, tl.maximum(x, 0.0), 0.0)
        tl.store(dst_ptr + li, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        R = B * C * H * W
        N = C * H * W
        out = torch.empty_like(x)
        flat_in = x.view(-1)
        flat_out = out.view(-1)
        BLK = 256
        NUM_PROGS = 256
        _relu_tril_kernel[(NUM_PROGS,)](
            flat_in, flat_out, B, C, H, W, R, N,
            NUM_PROGS=NUM_PROGS, BLK=BLK,
        )
        return out
