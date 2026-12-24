import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_dim0_kernel(X_ptr, Y_ptr, OUT_ptr,
                            total_inner, TOTAL,
                            BLOCK_SIZE: tl.constexpr):
    """Stack x and y along dim=0, then ceil.
    Output shape: (2, *x_shape). Flattened linear index i:
      stack_idx = i // total_inner (0 -> x, 1 -> y)
      inner_idx = i % total_inner
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < TOTAL

    stack_idx = offsets // total_inner
    inner_idx = offsets % total_inner

    x_mask = mask & (stack_idx == 0)
    y_mask = mask & (stack_idx == 1)

    x_vals = tl.load(X_ptr + inner_idx, mask=x_mask, other=0.0)
    y_vals = tl.load(Y_ptr + inner_idx, mask=y_mask, other=0.0)

    vals = tl.where(stack_idx == 0, x_vals, y_vals)
    vals = tl.ceil(vals)

    tl.store(OUT_ptr + offsets, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x_shape = x.shape
        total_inner = x.numel()

        # Build output shape: insert size-2 dim at self.dim
        out_shape_list = list(x_shape)
        out_shape_list.insert(self.dim, 2)
        out_shape = tuple(out_shape_list)

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        TOTAL = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(TOTAL, BLOCK_SIZE),)

        if self.dim == 0:
            # Direct: out flat layout matches (2, *x_shape) row-major
            _stack_ceil_dim0_kernel[grid](x, y, out, total_inner, TOTAL, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # For dim != 0: write into a (2, *x_shape) temp via Triton,
            # then use torch permute+contiguous for layout (no elementwise compute in torch).
            temp = torch.empty((2,) + tuple(x_shape), device=x.device, dtype=x.dtype)
            _stack_ceil_dim0_kernel[grid](x, y, temp, total_inner, TOTAL, BLOCK_SIZE=BLOCK_SIZE)
            dims = list(range(temp.dim()))
            dims.remove(0)
            dims.insert(self.dim, 0)
            out = temp.permute(dims).contiguous()

        return out
