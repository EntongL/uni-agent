import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X, Y,
    n, repeats,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    src = tl.where(mask, offs // repeats, 0)
    vals = tl.load(X + src)
    tl.store(Y + offs, vals, mask=mask)


@triton.jit
def _roll_kernel(
    X, Y,
    n, shift,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    src = tl.where(mask, (offs - shift) % n, 0)
    vals = tl.load(X + src)
    tl.store(Y + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        BLOCK = 128
        # expanded shape after repeat_interleave
        shape = list(x.shape)
        shape[self.dimensions] = shape[self.dimensions] * self.repeats
        x1 = torch.empty(shape, dtype=x.dtype, device=x.device)
        n1 = x1.numel()
        grid1 = (triton.cdiv(n1, BLOCK),)
        _repeat_interleave_kernel[grid1](
            x, x1, n1, self.repeats, BLOCK=BLOCK,
        )
        # roll (shape unchanged)
        x2 = torch.empty_like(x1)
        n2 = x2.numel()
        grid2 = (triton.cdiv(n2, BLOCK),)
        _roll_kernel[grid2](
            x1, x2, n2, self.shifts, BLOCK=BLOCK,
        )
        return x2
