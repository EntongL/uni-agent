import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(
    X, OUT,
    input_dim, stack_axis,
    N1, N2, N3,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    total = N1 * N2 * N3
    mask = offs < total
    # decompose linear index into (i1, i2, i3)
    i1 = offs // (N2 * N3)
    rem = offs % (N2 * N3)
    i2 = rem // N3
    i3 = rem % N3

    # load source value for the elementwise core (independent of k)
    sx = tl.load(X + i1 * N2 * N3 + i2 * N3 + i3, mask=mask, other=0.0)
    hs = sx * tl.minimum(tl.maximum(sx + 3.0, 0.0), 6.0) / 6.0

    # build output linear index depending on stack_axis and k
    out_idx = tl.zeros_like(offs)
    for k in range(input_dim):
        if stack_axis == 0:
            # shape (input_dim, N1, N2, N3)
            o = k * (N1 * N2 * N3) + i1 * N2 * N3 + i2 * N3 + i3
        elif stack_axis == 1:
            # shape (N1, input_dim, N2, N3)
            o = i1 * (input_dim * N2 * N3) + k * (N2 * N3) + i2 * N3 + i3
        else:
            # shape (N1, N2, input_dim, N3)
            o = i1 * (N2 * input_dim * N3) + i2 * (input_dim * N3) + k * N3 + i3
        tl.store(OUT + o, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        dev = x.device
        input_dim = self.input_dim
        stack_axis = self.stack_axis

        if stack_axis == 0:
            N1, N2, N3 = x.shape
            out = torch.empty((input_dim, N1, N2, N3), device=dev, dtype=x.dtype)
        elif stack_axis == 1:
            N1, N2, N3 = x.shape
            out = torch.empty((N1, input_dim, N2, N3), device=dev, dtype=x.dtype)
        else:
            N1, N2, N3 = x.shape
            out = torch.empty((N1, N2, input_dim, N3), device=dev, dtype=x.dtype)

        total = N1 * N2 * N3
        TILE = 256
        grid = (triton.cdiv(total, TILE),)
        _hardswish_stack_kernel[grid](
            x, out, input_dim, stack_axis, N1, N2, N3, TILE=TILE,
        )
        return out
