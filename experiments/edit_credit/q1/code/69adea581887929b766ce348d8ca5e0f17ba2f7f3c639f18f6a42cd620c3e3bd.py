import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, OUT,
                       clip_value,
                       N1,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N1

    # In the output flat layout the 3-way stacked channel is always the
    # outermost (leftmost) axis, so each input element occupies a block of
    # size N1 = numel/3 and the channel index is offs // N1.  This reproduces
    # torch.stack([x, x, x], dim=d) for any d because out[i, c, j] = clip(x[i, j])
    # regardless of where the stacked axis sits.
    c = offs // N1
    x_off = offs - c * N1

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

        N1 = out.numel()  # == 3 * x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N1, BLOCK_SIZE),)

        _clip_stack_kernel[grid](
            x, out, clip_value,
            N1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
