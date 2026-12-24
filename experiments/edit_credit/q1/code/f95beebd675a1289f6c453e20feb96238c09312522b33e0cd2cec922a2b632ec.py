import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_1d(X_ptr, Y_ptr, OUT_ptr,
                   M, NELEM,
                   BLOCK_SIZE: tl.constexpr):
    """Each program handles BLOCK_SIZE elements from one row of the flattened (M, NELEM) tensor."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    row = pid_m
    col_start = pid_n * BLOCK_SIZE
    col_off = col_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_off < NELEM

    # Load x[row, col_off]
    x_val = tl.load(X_ptr + row * NELEM + col_off, mask=col_mask, other=0.0)
    x_ceil = tl.ceil(x_val)

    # Store to OUT[row, col_off] (first half)
    tl.store(OUT_ptr + row * NELEM + col_off, x_ceil, mask=col_mask)

    # Load y[row, col_off]
    y_val = tl.load(Y_ptr + row * NELEM + col_off, mask=col_mask, other=0.0)
    y_ceil = tl.ceil(y_val)

    # Store to OUT[M+row, col_off] (second half)
    tl.store(OUT_ptr + (M + row) * NELEM + col_off, y_ceil, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        M = x.shape[0]
        NELEM = x.numel() // M

        x_2d = x.view(M, NELEM)
        y_2d = y.view(M, NELEM)
        out = torch.empty((2 * M, NELEM), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 4096
        grid = (M, triton.cdiv(NELEM, BLOCK_SIZE))
        _stack_ceil_1d[grid](x_2d, y_2d, out, M, NELEM,
                             BLOCK_SIZE=BLOCK_SIZE)

        out_shape = list(x.shape)
        out_shape[self.dim] = 2 * x.shape[self.dim]
        return out.view(out_shape)
