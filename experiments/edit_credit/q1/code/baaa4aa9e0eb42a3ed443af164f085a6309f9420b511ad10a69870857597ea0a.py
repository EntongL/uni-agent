import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_kernel(
    x_ptr, out_ptr,
    B, H, W, D,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    # x is (B, H, W); element index
    base = (b * H + h) * W + w

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D * D
    # output element linear index e in [0, D*D): e = i*D + j, i = e // D, j = e % D
    i = offs // D
    j = offs % D
    out_off = (((b * D + i) * D + j) * H + h) * W + w

    xv = tl.load(x_ptr + base)
    xv = xv * tl.maximum(tl.minimum(xv + 0.5, 3.0), 0.0) / 6.0

    tl.store(out_ptr + out_off, xv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        D = self.input_dim
        B, H, W = x.shape
        out = torch.empty((B, D, D, H, W), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(D * D)
        grid = (B * H * W,)
        _stack_hardswish_kernel[grid](x, out, B, H, W, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
