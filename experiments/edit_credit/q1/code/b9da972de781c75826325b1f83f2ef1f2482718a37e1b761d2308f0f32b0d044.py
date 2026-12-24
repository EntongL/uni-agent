import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(xp, yp,
                      R0, R1, R2, R3,
                      BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    # write offsets in natural order over the (contiguous) flipped tensor
    r3 = offs % R3
    q = offs // R3
    r2 = q % R2
    q = q // R2
    r1 = q % R1
    q = q // R1
    r0 = q % R0

    # map flipped position -> original position (flip dims 0 and 1, keep 2/3)
    o0 = R0 - 1 - r0
    o1 = R1 - 1 - r1
    roff = o0 * (R1 * R2 * R3) + o1 * (R2 * R3) + r2 * R3 + r3

    x = tl.load(xp + roff)
    x = tl.clamp(x, -1.0, 1.0)
    tl.store(yp + offs, x)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # contiguous view of the flipped tensor only fixes the output layout;
        # the kernel must read from the original (unit-stride) tensor using the
        # original-index expression.
        out = torch.flip(x, [0, 1]).contiguous()
        R0, R1, R2, R3 = out.shape
        xc = x.contiguous()
        N = R0 * R1 * R2 * R3
        BLK = 256
        grid = (triton.cdiv(N, BLK),)
        _flip_clip_kernel[grid](xc, out, R0, R1, R2, R3, BLK=BLK)
        return out
