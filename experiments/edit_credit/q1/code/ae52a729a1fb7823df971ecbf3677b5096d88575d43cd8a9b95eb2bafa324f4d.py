import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_scale_mul_kernel(
    x_ptr,
    out_ptr,
    HW,          # per-position element count = H * W
    C: tl.constexpr,
    CBLK: tl.constexpr,   # power-of-two channel block (>= C), masked
    EBLK: tl.constexpr,
    s,
):
    """Fused: out[b, c, hw] = x[b, c, hw] * s * maxover_c(x[b, :, hw]).

    x is contiguous (N, C, H, W); element offset = b*C*HW + c*HW + hw.
    Grid (N, HW//EBLK): program (b, tile) owns EBLK positions hw for batch b.
    It loads a (CBLK x EBLK) channel x position block masked on the channel
    axis (c < C), max-reduces over the channel axis to get the per-position
    channel max, then writes out[b, c, hw] = x[b, c, hw] * s * max for every
    channel c < C in a single fused launch.
    """
    b = tl.program_id(0)
    tile = tl.program_id(1)
    hw_offs = tile * EBLK + tl.arange(0, EBLK)

    base = x_ptr + b * C * HW
    cc = tl.arange(0, CBLK)
    cmask = cc < C

    x2d = tl.load(base + cc[:, None] * HW + hw_offs[None, :],
                  mask=cmask[:, None], other=float("-inf"))
    m = tl.max(x2d, axis=0)              # (EBLK,) per-position channel max

    ob = out_ptr + b * C * HW
    res = x2d * (s * m)[None, :]
    tl.store(ob + cc[:, None] * HW + hw_offs[None, :], res,
             mask=cmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        device = x.device
        s = float(self.scaling_factor)

        out = torch.empty_like(x)
        # smallest power of two >= C, without any loop construct
        CBLK = 1 << (C - 1).bit_length()

        EBLK = 256
        _max_scale_mul_kernel[(N, HW // EBLK)](
            x, out, HW, C=C, CBLK=CBLK, EBLK=EBLK, s=s)

        return out
