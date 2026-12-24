import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(xp, yp,
                      R0, R1, R2, R3,
                      BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    # decompose the linear position in the flipped (row-major) output layout
    r3 = offs % R3
    q = offs // R3
    r2 = q % R2
    q = q // R2
    r1 = q % R1
    q = q // R1
    r0 = q % R0

    # flip dims 0 and 1 to recover the original source position; keep 2 and 3
    o0 = R0 - 1 - r0
    o1 = R1 - 1 - r1
    roff = o0 * (R1 * R2 * R3) + o1 * (R2 * R3) + r2 * R3 + r3

    valid = offs < R0 * R1 * R2 * R3
    x = tl.load(xp + roff, mask=valid)
    x = tl.clamp(x, -1.0, 1.0)
    tl.store(yp + offs, x, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R0, R1, R2, R3 = x.shape
        out = torch.empty_like(x)
        N = R0 * R1 * R2 * R3
        BLK = 256
        grid = (triton.cdiv(N, BLK),)
        _flip_clip_kernel[grid](x, out, R0, R1, R2, R3, BLK=BLK)
        return out
