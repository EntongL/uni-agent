import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_dim1_kernel(X, Out,
                              B, C, HW,
                              BLOCK_C: tl.constexpr,
                              BLOCK_HW: tl.constexpr):
    """Reference operator: x = torch.tanh(x); x = F.softmax(x, dim=1).

    Reference input is [B, C, H, W] (e.g. [16, 3, 256, 256]); dim=1 is the
    C (channel) axis of length C.  Each program owns one (b, hw-position) and
    reduces over the C axis (axis 0 of the loaded [C, HW] tile).
    """
    pid_hw = tl.program_id(0)
    pid_b = tl.program_id(1)

    hw_start = pid_hw * BLOCK_HW
    hw_off = hw_start + tl.arange(0, BLOCK_HW)
    c_off = tl.arange(0, BLOCK_C)

    base = X + (pid_b * C) * HW
    offs = c_off[:, None] * HW + hw_off[None, :]
    mask = (c_off[:, None] < C) & (hw_off[None, :] < HW)

    x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)

    # tanh(x) computed with the numerically-stable exp form (matches torch.tanh).
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1); for masked lanes x=-inf -> e=0 -> tanh=-1.
    twox = 2.0 * x
    # guard: masked lanes (x = -inf) -> treat tanh contribution as -inf so it is
    # excluded from the softmax max (masked out below anyway).
    em = tl.exp(twox)
    y = (em - 1.0) / (em + 1.0)
    y = tl.where(mask, y, float('-inf'))  # [C, HW]

    # softmax over dim=1 == the C axis (axis 0 of this tile), per (b, hw).
    m = tl.max(y, axis=0)
    p = tl.exp(y - m)
    s = tl.sum(p, axis=0)
    out = p / s

    tl.store(Out + (pid_b * C) * HW + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 128
        grid = (triton.cdiv(HW, BLOCK_HW), B)
        _tanh_softmax_dim1_kernel[grid](x2, out, B, C, HW,
                                        BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
