import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    # Pure elementwise sin over a contiguous 1-D view of the already-rolled
    # tensor.  The roll is performed in torch (canonical layout), so no NPU
    # stride bookkeeping is needed here and the output stays contiguous.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.sin(x)
    tl.store(Y + offs, y, mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = tuple(shift_amount)

    def forward(self, x):
        s1, s2 = self.shift_amount
        # Perform the roll in torch so it runs on the canonical layout that
        # torch.roll itself uses; the result is contiguous.
        rolled = torch.roll(x, shifts=(s1, s2), dims=(1, 2))
        out = torch.empty_like(rolled)
        total = rolled.numel()
        if total == 0:
            return out
        BLOCK_SIZE = _next_pow2(min(1024, max(1, total)))
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_sin_kernel[grid](rolled, out, total, BLOCK_SIZE)
        return out
