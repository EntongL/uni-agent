import torch
import triton
import triton.language as tl


@triton.jit
def _floor_rem2_kernel(Xp, Op, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(Xp + offsets, mask=mask)
    xf = tl.floor(x)
    # remainder of floored value mod 2, matching torch.remainder(floored, 2)
    # torch.remainder(a, b) = a - b * floor(a / b); for b=2 and a=floored (integer-valued float)
    r = xf - 2.0 * tl.floor(xf / 2.0)
    tl.store(Op + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_rem2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
