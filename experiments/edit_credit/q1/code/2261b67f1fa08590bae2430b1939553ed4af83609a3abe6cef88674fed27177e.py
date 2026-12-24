import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(xp, yp,
                      R0, R1, R2, R3,
                      BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    # read offsets in natural order over the (contiguous) flipped tensor
    r3 = offs % R3
    q = offs // R3
    r2 = q % R2
    q = q // R2
    r1 = q % R1
    q = q // R1
    r0 = q % R0

    # map to original (unflipped) indices for dims 0 and 1 (flipped), 2/3 identity
    or0 = R0 - 1 - r0
    or1 = R1 - 1 - r1
    roff = or0 * (R1 * R2 * R3) + or1 * (R2 * R3) + r2 * R3 + r3

    x = tl.load(xp + roff)
    x = tl.clamp(x, -1.0, 1.0)
    tl.store(yp + offs, x)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # make a contiguous view of the flipped tensor so the output layout
        # matches torch.flip; the kernel reads original positions and writes
        # contiguous flipped positions.
        xf = x.flip([0, 1]).contiguous()
        R0, R1, R2, R3 = xf.shape
        out = torch.empty_like(xf)
        N = R0 * R1 * R2 * R3
        BLK = 256
        grid = (triton.cdiv(N, BLK),)
        _flip_clip_kernel[grid](xf, out, R0, R1, R2, R3, BLK=BLK)
        return out
