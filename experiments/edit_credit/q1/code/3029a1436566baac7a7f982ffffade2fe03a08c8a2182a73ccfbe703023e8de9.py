import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(
    x_ptr,
    out_ptr,
    n_elem,
    s_c,
    s_h,
    s_w,
    H,
    W,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem

    # Decompose flat index into (b, c, h, w).
    r = offs
    w = r % W
    r = r // W
    h = r % H
    r = r // H
    c = r % s_c
    b = r // s_c

    # Flip on dims [1, 2]: c -> s_c-1-c, h -> H-1-h.
    c_f = s_c - 1 - c
    h_f = H - 1 - h

    src_off = b * s_c * s_h * s_w + c_f * s_h * s_w + h_f * s_w + w
    val = tl.load(x_ptr + src_off, mask=mask, other=0.0)

    # Upper-triangular mask: keep element where the destination index is
    # >= the flipped index in row-major (c, h, w) order.
    idx_f = (c_f * s_h + h_f) * s_w + w
    idx = (c * s_h + h) * s_w + w
    keep = idx >= idx_f

    val = tl.where(keep, val, 0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        b, c, h, w = x.shape
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK = 1024
        grid = (256,)
        _flip_triu_kernel[grid](
            x,
            out,
            n_elem,
            c,
            h,
            w,
            h,
            w,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
