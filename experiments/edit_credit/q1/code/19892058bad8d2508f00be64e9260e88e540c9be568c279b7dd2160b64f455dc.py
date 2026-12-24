import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_flat_kernel(src_ptr, dst_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    # Elementwise y = exp(x) - 1 over a flat view of an arbitrary-shape tensor.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(src_ptr + offs, mask=mask)
    y = tl.exp(x) - 1.0
    tl.store(dst_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        # Reference: torch.stack([expm1(xi) for xi in x]).
        # Iterating a 2-D (R, C) tensor yields R rows of shape (C,); stacking
        # them reproduces shape (R, C) with out[i, :] = expm1(x[i, :]).
        # This is elementwise expm1 over the whole tensor, output same shape.
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        if n_elem > 0:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
            _expm1_flat_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
