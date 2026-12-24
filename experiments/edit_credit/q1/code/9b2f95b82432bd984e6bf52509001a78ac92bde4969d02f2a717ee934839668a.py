import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    x_ptr, out_ptr,
    n_out, n_total,
    input_dim1, input_dim2,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(x_ptr + input_dim1 + offs, mask=mask)

    # torch.logical_or on a non-boolean (float) tensor: result is 1.0 where
    # (a != 0) | (b != 0), else 0.0.  Compute in the float domain to preserve
    # the reference's float dtype.
    res = ((a != 0.0) | (b != 0.0)).to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        B = x.shape[0]
        n_out = self.input_dim2 - self.input_dim1
        n_total = x.numel()
        out = torch.empty((B, n_out), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        n_blocks = (n_out + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (B * n_blocks,)
        _flatten_logical_or_kernel[grid](
            x, out, n_out, n_total,
            self.input_dim1, self.input_dim2,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
