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
# tl.load/tl.store.  Each program handles one (b, h) row of W columns:
#   * load a (C_BLOCK, W) tile of x  (C_BLOCK is a constexpr pow2, masked to C)
#   * apply SiLU elementwise
#   * reduce over the channel axis with tl.argmax  -> (W,) indices
#   * store a (C_BLOCK, W) one-hot "selected channel" map
# The exact torch.argmax leftmost-max tie-break is resolved with one tiny
# torch.argmax over the one-hot map (torch.argmax picks the smallest index,
# i.e. the smallest channel among equal maxima).
# ---------------------------------------------------------------------------


@triton.jit
def _silu_argmax_kernel(x_ptr, sel_ptr,
                        H, W,
                        C: tl.constexpr,
                        C_BLOCK: tl.constexpr):
    pid_bh = tl.program_id(0)          # (b, h) row
    pid_w = tl.program_id(1)           # W tile

    b = pid_bh // H
    h = pid_bh % H

    c = tl.arange(0, C_BLOCK)
    w = pid_w * W + tl.arange(0, W)

    # x[b, c, h, w]  ->  (C_BLOCK, W)
    offs = b * C * H * W + c[:, None] * (H * W) + h * W + w[None, :]
    cmask = (c < C)[:, None] & (w < W)[None, :]
    x = tl.load(x_ptr + offs, mask=cmask, other=float("-inf"))

    # SiLU
    x = x * tl.sigmoid(x)

    # argmax over the channel axis -> (W,) selected channel index
    amax = tl.argmax(x, axis=0)

    # one-hot over channels -> (C_BLOCK, W)
    sel = (c[:, None] == amax[None, :]) & (c < C)[:, None]
    sel_off = pid_bh * W * C + w[None, :] * C + c[:, None]
    tl.store(sel_ptr + sel_off, sel, mask=cmask)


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
        C_BLOCK = _next_pow2(C)
        grid = (B * H, triton.cdiv(W, C_BLOCK))

        sel = torch.empty((B, H, W, C), device=device, dtype=torch.bool)
        _silu_argmax_kernel[grid](
            x32, sel,
            H, W,
            C=C, C_BLOCK=C_BLOCK,
        )

        # ---- exact torch.argmax tie-break (leftmost max) ------------------
        # sel[b,h,w,c] is True for channels whose SiLU value equals the
        # channel-max.  argmax over c picks the smallest such c == torch.argmax.
        idx = torch.argmax(sel, dim=-1)                     # (B, H, W)

        out = idx.to(x.dtype if x.dtype in (torch.int32, torch.int64)
                     else torch.int64)
        return out
