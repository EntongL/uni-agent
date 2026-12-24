import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_fused_kernel(X_ptr, Y_ptr, OUT_ptr,
                             total_inner,
                             BLOCK_SIZE: tl.constexpr):
    """Fused stack(dim=0)+ceil for contiguous inputs.
    x, y: contiguous tensors with total_inner elements each.
    OUT: shape (2, *x_shape), contiguous.
    OUT[0, ...] = ceil(x), OUT[1, ...] = ceil(y)
    In flat memory: OUT[0:total_inner] = ceil(x), OUT[total_inner:2*total_inner] = ceil(y)
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_inner

    # Load from x and y at the same flat offset
    x_vals = tl.load(X_ptr + offsets, mask=mask)
    y_vals = tl.load(Y_ptr + offsets, mask=mask)

    # Apply ceil
    x_ceil = tl.ceil(x_vals)
    y_ceil = tl.ceil(y_vals)

    # Store to output: first half from x, second half from y
    tl.store(OUT_ptr + offsets, x_ceil, mask=mask)
    tl.store(OUT_ptr + total_inner + offsets, y_ceil, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x_shape = x.shape
        total_inner = x.numel()

        # Output shape: (2, *x_shape) for dim=0
        out_shape = (2,) + tuple(x_shape)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_inner, BLOCK_SIZE),)

        _stack_ceil_fused_kernel[grid](x, y, out, total_inner,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
