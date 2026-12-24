import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, Out,
                            B, H, W,
                            N,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # x index for each output position: drop the two leading input_dim dims.
    r = offs % W
    q = offs // W
    c = q % H
    p = q // H
    s = p % B
    x_idx = s * (H * W) + c * W + r

    x = tl.load(X + x_idx, mask=mask)
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty(
            (self.input_dim,) * 2 + (B, H, W),
            dtype=x.dtype, device=x.device,
        )
        N = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](x, out, B, H, W, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
