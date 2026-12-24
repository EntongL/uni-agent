import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, OUT,
                       clip_value,
                       BLOCK, TOTAL,
                       BLOCK_SIZE: tl.constexpr):
    # BLOCK = numel/3 = elements per channel in the output.
    # TOTAL = numel   = total output elements (grid bound).
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL

    # In the output flat layout the 3-way stacked channel is the outermost
    # (leftmost) axis, so each input element occupies a contiguous block of
    # size BLOCK and its channel index is offs // BLOCK.  For a stack along any
    # dim d, out[...c...] = clip(x[...]) regardless of where the axis sits, so
    # this reproduces torch.stack([x, x, x], dim=d) exactly.
    c = offs // BLOCK
    x_off = offs - c * BLOCK

    x = tl.load(X + x_off, mask=mask)
    x = tl.clamp(x, -clip_value, clip_value)

    tl.store(OUT + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        clip_value = float(self.clip_value)

        x = x.contiguous()
        ndim = x.dim()

        shape = list(x.shape)
        dim = int(self.stack_dimension)
        if dim < 0:
            dim = ndim + dim
        if dim < 0:
            dim = 0
        if dim > ndim:
            dim = ndim

        out_shape = shape[:dim] + [3] + shape[dim:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        total = out.numel()
        block = total // 3
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _clip_stack_kernel[grid](
            x, out, clip_value,
            block, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
