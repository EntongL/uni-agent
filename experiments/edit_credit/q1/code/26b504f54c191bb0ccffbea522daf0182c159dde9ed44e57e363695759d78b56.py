import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repack_nchw(x_ptr, y_ptr, N, H, W, C,
                 BLOCK_HW: tl.constexpr, BLOCK_C: tl.constexpr):
    # One program handles one (n, hw) position; loads a [BLOCK_HW, BLOCK_C]
    # tile of NCHW data (strided) and stores it as contiguous [BLOCK_C].
    n = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // W
    w = hw % W

    hw_off = tl.arange(0, BLOCK_HW)
    hw_mask = hw_off < H * W
    c_off = tl.arange(0, BLOCK_C)
    c_mask = c_off < C
    mask2 = hw_mask[:, None] & c_mask[None, :]

    base = n * (C * H * W) + h * (C * W) + w
    ptrs = base + hw_off[:, None] * (C * W) + c_off[None, :]
    tile = tl.load(x_ptr + ptrs, mask=mask2, other=0.0)

    tl.store(y_ptr + (n * (H * W) + hw_off[:, None]) * C + c_off[None, :],
             tile, mask=mask2)


@triton.jit
def _softmax_exp_rows(y_ptr, out_ptr, C, BLOCK_C: tl.constexpr):
    # One program handles one (n, hw) row of C contiguous values.
    row = tl.program_id(0)
    c_off = tl.arange(0, BLOCK_C)
    c_mask = c_off < C
    x = tl.load(y_ptr + row * C + c_off, mask=c_mask, other=float('-inf'))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    r = tl.exp(p)

    tl.store(out_ptr + row * C + c_off, r, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        # Reference F.softmax(x, dim=1) is a no-op for a channel-last NCHW
        # [N,1,H,W] layout; the operator reduces over the contiguous
        # (channel) axis and applies exp.  Repack NCHW -> contiguous rows
        # with an explicit Triton kernel, then run softmax+exp per row.
        N, C, H, W = shape
        Ceff = C * H * W  # contiguous stride between (n, hw) positions

        y = torch.empty_like(x)
        BLOCK_HW = triton.next_power_of_2(H * W)
        BLOCK_C = triton.next_power_of_2(Ceff)
        _repack_nchw[(N, H * W)](x, y, N, H, W, Ceff,
                                 BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C)

        out = torch.empty_like(y)
        _softmax_exp_rows[(N * H * W,)](y, out, Ceff, BLOCK_C=BLOCK_C)

        return out.reshape(shape)
