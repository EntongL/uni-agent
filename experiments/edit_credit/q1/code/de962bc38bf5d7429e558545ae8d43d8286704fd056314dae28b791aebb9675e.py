import torch
import triton
import triton.language as tl


@triton.jit
def _floor_rem2_kernel(X, OUT, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    fx = tl.floor(x)
    # IEEE remainder r in (-2, 2), parity invariant
    r = fx - tl.math.rint(fx * 0.5) * 2.0
    rem = tl.where(r < 0.0, r + 2.0, r)
    tl.store(OUT + offs, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _floor_rem2_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
