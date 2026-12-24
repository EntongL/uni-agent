import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_flat(X_ptr, Y_ptr, OUT_ptr,
                     M, NELEM, TOTAL_OUT,
                     BLOCK_SIZE: tl.constexpr):
    """Flat kernel: each program handles a contiguous chunk of the output tensor.
    Output layout: [ceil(x_0), ceil(x_1), ..., ceil(x_{M-1}), ceil(y_0), ..., ceil(y_{M-1})]
    where each x_i/y_i is NELEM elements.
    We flatten everything to 1D: OUT has 2*M*NELEM elements.
    For output index [0, M*NELEM): comes from X (ceil)
    For output index [M*NELEM, 2*M*NELEM): comes from Y (ceil)
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL_OUT

    half_size = M * NELEM

    # Determine if we're in X region or Y region
    # For elements in [0, half_size): source is X, offset = offs
    # For elements in [half_size, 2*half_size): source is Y, offset = offs - half_size

    in_x_region = offs < half_size
    src_off_x = offs  # valid when in_x_region
    src_off_y = offs - half_size  # valid when ~in_x_region

    # Load from X (masked to only x region)
    mask_x = mask & in_x_region
    x_val = tl.load(X_ptr + src_off_x, mask=mask_x, other=0.0)
    x_ceil = tl.ceil(x_val)

    # Load from Y (masked to only y region)
    mask_y = mask & (~in_x_region)
    y_val = tl.load(Y_ptr + src_off_y, mask=mask_y, other=0.0)
    y_ceil = tl.ceil(y_val)

    # Combine: where in_x_region, use x_ceil; else use y_ceil
    result = tl.where(in_x_region, x_ceil, y_ceil)

    tl.store(OUT_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        M = x.shape[0]
        NELEM = x.numel() // M
        TOTAL_OUT = 2 * M * NELEM

        x_flat = x.view(-1)
        y_flat = y.view(-1)
        out_flat = torch.empty(TOTAL_OUT, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 8192
        grid = (triton.cdiv(TOTAL_OUT, BLOCK_SIZE),)
        _stack_ceil_flat[grid](x_flat, y_flat, out_flat, M, NELEM, TOTAL_OUT,
                               BLOCK_SIZE=BLOCK_SIZE)

        out_shape = list(x.shape)
        out_shape[self.dim] = 2 * x.shape[self.dim]
        return out_flat.view(out_shape)
