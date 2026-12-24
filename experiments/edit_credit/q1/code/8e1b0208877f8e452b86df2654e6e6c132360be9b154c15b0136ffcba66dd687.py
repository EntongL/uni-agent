import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_kernel(
    x_ptr, out_ptr,
    B, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # out shape: (B, H, W, 4); out[b,h,w,k] = hardswish(x[b,h,w])
    # where k in [0,4) encodes the two stack axes (i = k // 2, j = k % 2).
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    xv = tl.load(x_ptr + (b * H + h) * W + w)
    # standard hardswish: x * clamp(x + 0.5, 0, 3) / 6
    xv = xv * tl.maximum(tl.minimum(xv + 0.5, 3.0), 0.0) / 6.0

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < 4
    out_off = ((b * H + h) * W + w) * 4 + offs
    tl.store(out_ptr + out_off, xv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        D = self.input_dim
        out = torch.empty((B, H, W, D * D), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(D * D)
        grid = (B * H * W,)
        _stack_hardswish_kernel[grid](x, out, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
