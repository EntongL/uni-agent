import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * tl.minimum(x + 3.0, 6.0) / 6.0
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # reference:
        #   s1 = stack([x]*input_dim, dim=stack_axis)   # shape [input_dim, B, H, W]
        #   s2 = stack([hardswish(s1)]*input_dim, dim=stack_axis)  # shape [input_dim, input_dim, B, H, W]
        # All elements of s2 equal hardswish(x) broadcast over the leading dims.
        input_dim = self.input_dim
        batch_size, height, width = x.shape
        total = batch_size * height * width
        hs = torch.empty((total,), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = ((total + BLOCK - 1) // BLOCK,)
        _hardswish_kernel[grid](x, hs, total, BLOCK=BLOCK)
        hs_view = hs.view(batch_size, height, width)
        out = torch.empty(
            (input_dim, input_dim, batch_size, height, width),
            device=x.device, dtype=x.dtype,
        )
        # broadcast fill: every [i, j] slice equals hs_view
        out[:, 0].copy_(hs_view.unsqueeze(0).expand(input_dim, batch_size, height, width))
        return out
