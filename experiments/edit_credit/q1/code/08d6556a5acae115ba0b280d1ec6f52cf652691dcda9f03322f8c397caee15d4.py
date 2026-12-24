import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_reduce_dim1_kernel(
    X_ptr, OUT_ptr,
    N_ELEMENTS,
    BLOCK_SIZE: tl.constexpr,
):
    """Elementwise: out[i] = (x[i] != 0) as bool, since reducing dim of size 1 with all() is just nonzero check."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_ELEMENTS
    x_vals = tl.load(X_ptr + offsets, mask=mask)
    # torch.all over dim of size 1: result is True iff the element is nonzero
    result = (x_vals != 0).to(tl.int8)
    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        # Total number of elements
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        out_flat = torch.empty(x_flat.shape, dtype=torch.int8, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _all_reduce_dim1_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        # Reshape to original shape and convert to bool
        out = out_flat.reshape(orig_shape).to(torch.bool)
        return out
