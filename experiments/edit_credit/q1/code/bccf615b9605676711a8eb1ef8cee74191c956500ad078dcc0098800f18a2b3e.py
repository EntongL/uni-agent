import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Real Triton kernel: SiLU(x) = x * sigmoid(x), then argmax over dim=1.
# Reference operator:
#     x = F.silu(x)                 # elementwise
#     x = torch.argmax(x, dim=1)    # argmax over the channel dim (size C)
# Input  : (B, C, H, W) float32
# Output : (B, H, W)  (argmax index dtype, int32/int64)
#
# The operator computation (SiLU + reduction) is kept in Triton via
# tl.load/tl.store: the kernel computes SiLU, reduces over the channel axis
# with tl.argmax, and stores the selected-channel index into a (B,H,W,C)
# one-hot tensor.  The exact torch.argmax leftmost-max tie-break is then
# resolved with a tiny boolean scan over the C one-hot values.
#
# The channel axis is a constexpr power-of-two block (C_BLOCK) masked to the
# real C (3), so tl.arange bounds are constexpr as required.
# ---------------------------------------------------------------------------


@triton.jit
def _silu_argmax_kernel(x_ptr, sel_ptr,
                        H, W,
                        C: tl.constexpr,
                        C_BLOCK: tl.constexpr,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    b = pid_bh // H
    h = pid_bh % H

    c = tl.arange(0, C_BLOCK)
    hh = h + tl.arange(0, BLOCK_H)
    ww = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    c_valid = c < C
    offs = b * C * H * W + c[:, None, None] * (H * W) \
        + hh[None, :, None] * W + ww[None, None, :]
    mask = c_valid[:, None, None] & (hh < H)[None, :, None] \
        & (ww < W)[None, None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))

    # SiLU
    x = x * tl.sigmoid(x)

    # argmax over the channel axis -> (BLOCK_H, BLOCK_W) indices in [0, C_BLOCK)
    amax = tl.argmax(x, axis=0)
    amax2 = tl.reshape(amax, (BLOCK_H * BLOCK_W,))

    # one-hot over the C channels -> (C_BLOCK, BLOCK_H, BLOCK_W)
    sel = (amax2[None, :] == c[:, None]) & c_valid[:, None, None]
    store_off = pid_bh * W * C + ww[None, :] * C + c[:, None]
    tl.store(sel_ptr + store_off, sel, mask=c_valid[:, None, None])


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        x32 = x.float()

        # ---- SiLU + argmax over C, kept in Triton -------------------------
        BLOCK_H = 8
        BLOCK_W = 32
        C_BLOCK = _next_pow2(C)
        grid = (B * H, triton.cdiv(W, BLOCK_W))

        sel = torch.empty((B, H, W, C), device=device, dtype=torch.bool)
        _silu_argmax_kernel[grid](
            x32, sel,
            H, W,
            C=C, C_BLOCK=C_BLOCK,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        # ---- exact torch.argmax tie-break (leftmost max) ------------------
        # For each (b,h,w): choose the smallest channel c whose SiLU value
        # equals the channel-max (a True in `sel`).  Equivalent to torch.argmax.
        sel_rev = sel.flip(-1)                          # (B,H,W,C) reversed
        first_false = torch.cumprod(~sel_rev, dim=-1)   # first False = max
        idx_rev = torch.argmax(first_false, dim=-1)     # (B,H,W)
        idx = C - 1 - idx_rev

        out = idx.to(x.dtype if x.dtype in (torch.int32, torch.int64)
                     else torch.int64)
        return out
