import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_kernel(X_ptr, Y_ptr, OUT_ptr,
                       S0, S1, S2, S3,
                       HALF_S0,  # number of slices from x (== y)
                       BLOCK_SIZE: tl.constexpr):
    """
    Stack x and y along dim 0, then ceil.
    x shape: (S0, S1, S2, S3)
    y shape: (S0, S1, S2, S3)
    out shape: (2*S0, S1, S2, S3)

    Each program handles a 1D tile of the output tensor.
    The output is laid out as: first S0*S1*S2*S3 elements from x, next from y.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    total_elements = 2 * HALF_S0 * S1 * S2 * S3
    half_total = HALF_S0 * S1 * S2 * S3

    # We process elements in the output tensor linearly.
    # Output linear index i maps to:
    #   if i < half_total: source is X at linear index i
    #   else: source is Y at linear index (i - half_total)

    # Load and compute in tiles
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    # Determine which source and what source index
    is_x = offs < half_total
    src_idx_x = offs  # valid when is_x
    src_idx_y = offs - half_total  # valid when ~is_x

    # Load from X (masked to only is_x elements)
    mask_x = mask & is_x
    val_x = tl.load(X_ptr + src_idx_x, mask=mask_x, other=0.0)

    # Load from Y (masked to only ~is_x elements)
    mask_y = mask & (~is_x)
    val_y = tl.load(Y_ptr + src_idx_y, mask=mask_y, other=0.0)

    # Combine
    val = tl.where(is_x, val_x, val_y)

    # Apply ceil
    val_ceil = tl.ceil(val)

    # Store
    tl.store(OUT_ptr + offs, val_ceil, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        # x, y have shape (32, 3, 256, 256), dim=0
        # Output: stack along dim 0 then ceil -> shape (64, 3, 256, 256)
        x_shape = x.shape
        y_shape = y.shape
        x_flat = x.contiguous().view(-1)
        y_flat = y.contiguous().view(-1)

        out_shape = list(x_shape)
        out_shape[self.dim] = x_shape[self.dim] + y_shape[self.dim]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        out_flat = out.view(-1)

        total_elements = out_flat.numel()
        half_total = x_flat.numel()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _stack_ceil_kernel[(grid,)](
            x_flat, y_flat, out_flat,
            x_shape[0], x_shape[1], x_shape[2], x_shape[3],
            half_total,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
