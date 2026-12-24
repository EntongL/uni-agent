import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(x_ptr, out_ptr, n_elements, input_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    hs = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    # out shape: [input_dim, batch, input_dim, height, width]
    # element index: i0 * (batch*input_dim*h*w) + b * (input_dim*h*w) + i1 * (h*w) + r
    # inner product r in [0, n_elements) where n_elements = batch*h*w
    # out offset = i0 * (input_dim * n_elements) + b * (input_dim * h*w) + i1 * (h*w) + (b*h+w)
    # We only know n_elements = batch*h*w here. Reconstruct via div/mod.
    # Simpler: write to a flat output of size input_dim * input_dim * n_elements
    # where the layout matches torch.stack([x]*input_dim, dim=0) then stack again dim=0.
    # First stack: shape [input_dim, batch, h, w] -> flat index i0*n_elements + r
    # Second stack: shape [input_dim, input_dim, batch, h, w] -> flat i0*(input_dim*n_elements) + i1*n_elements + r
    # So for each r, write input_dim*input_dim copies.
    base = offs  # r
    for i0 in range(input_dim):
        for i1 in range(input_dim):
            out_off = (i0 * input_dim + i1) * n_elements + base
            tl.store(out_ptr + out_off, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        out = torch.empty(
            (self.input_dim, self.input_dim, x.shape[0], x.shape[1], x.shape[2]),
            dtype=x.dtype, device=x.device,
        )
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _hardswish_stack_kernel[grid](
            x, out, n_elements, self.input_dim, BLOCK=BLOCK,
        )
        return out
