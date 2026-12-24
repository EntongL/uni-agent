import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(
    x_ptr,
    out_ptr,
    input_dim,
    stack_axis,
    b,
    c,
    d,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    total = b * c * d

    mask = offs < total
    d0 = tl.where(mask, offs % d, 0)
    t = tl.where(mask, offs // d, 0)
    c0 = tl.where(mask, t % c, 0)
    b0 = tl.where(mask, t // c, 0)

    # x has shape (b, c, d); every stacked copy shares the same source value
    val = tl.load(x_ptr + b0 * (c * d) + c0 * d + d0, mask=mask)
    hs = val * tl.maximum(tl.minimum(val + 3.0, 6.0), 0.0) / 6.0

    # out has shape (input_dim, input_dim, b, c, d); all copies equal hs
    s1 = offs // total
    s0 = offs // (input_dim * total)
    out_off = s0 * (input_dim * total) + s1 * total + b0 * (c * d) + c0 * d + d0
    tl.store(out_ptr + out_off, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dim = self.input_dim
        stack_axis = self.stack_axis
        x = x.contiguous()

        b, c, d = x.shape
        if stack_axis == 0:
            out = torch.empty((input_dim, input_dim, b, c, d), device=x.device, dtype=x.dtype)
        else:
            raise ValueError("only stack_axis=0 is supported")

        total = b * c * d
        TILE = 1024
        grid = (triton.cdiv(total, TILE),)
        _hardswish_stack_kernel[grid](
            x, out,
            input_dim, stack_axis,
            b, c, d,
            TILE=TILE,
        )
        return out
