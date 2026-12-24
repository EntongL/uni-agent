import torch
import triton
import triton.language as tl


@triton.jit
def _floor_rem2_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    xf = tl.floor(x)
    # torch.remainder(xf, 2): result has sign of divisor (positive), in [0, 2)
    # remainder = xf - 2 * floor_div(xf, 2) where floor_div is floor division
    q = tl.floor(xf / 2.0)
    res = xf - 2.0 * q
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        # grid over flattened elements
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _floor_rem2_kernel[(total_blocks,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
