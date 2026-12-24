import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    # int32 -> fp32 bitcast of 0.5 (0x3F000000); avoids the int64->fp32 bitcast bug.
    HALF = (0x3F000000).to(tl.float32, bitcast=True)
    ZERO = (0x00000000).to(tl.float32, bitcast=True)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # round half away from zero: sign * floor(|x| + 0.5)
    sgn = tl.where(x < ZERO, -1.0, 1.0)
    mag = tl.floor(tl.abs(x) + HALF)
    r = sgn * mag
    y = tl.where(r < ZERO, ZERO, r)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _round_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
