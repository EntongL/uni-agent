import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, Out, N, M, BLOCK: tl.constexpr):
    # X is the input tensor (N elements). Out is the flattened result tensor
    # (M elements) that the reference builds via two torch.stack calls.
    # The reference applies nn.Hardswish twice:
    #   s1 = stack([x]*d, axis)         -> every element == x
    #   s2 = stack([hardswish(s1)]*d, axis) -> every element == hardswish(hardswish(x))
    # So the returned tensor is uniformly filled with f(f(x)).
    pid = tl.program_id(0)
    out_offs = pid * BLOCK + tl.arange(0, BLOCK)
    out_mask = out_offs < M
    src = out_offs % N
    x = tl.load(X + src, mask=out_mask)
    y = x * tl.minimum(x + 3.0, 6.0) / 6.0
    y = y * tl.minimum(y + 3.0, 6.0) / 6.0
    tl.store(Out + out_offs, y, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dim = self.input_dim
        batch_size, height, width = x.shape
        n = batch_size * height * width
        m = input_dim * input_dim * n
        out = torch.empty((input_dim, input_dim, n), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = ((m + BLOCK - 1) // BLOCK,)
        _hardswish_stack_kernel[grid](x, out, n, m, BLOCK=BLOCK)
        return out
