import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    v = tl.log(1.0 + x)
    # torch.round is round-half-to-even (banker's rounding).
    # floor(v + 0.5) rounds halves up; correct the exact-half case to the even side.
    fl = tl.floor(v)
    frac = v - fl
    half = frac == 0.5
    rounded = tl.floor(v + 0.5) - tl.where(half, 1.0, 0.0)
    tl.store(Y + offsets, rounded, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log1p_round_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
