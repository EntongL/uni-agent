import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mul_scalar_kernel(
    x_ptr,          # * in  : input activation (contiguous elementwise view)
    w_ptr,          # scalar in: weight scalar tensor
    out_ptr,        # * out : result
    n_elements,     # total number of elements (i32)
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles a contiguous tile of the flattened elementwise tensor.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)

    # Weight is a 0-d scalar tensor; load its single value and broadcast.
    w_val = tl.load(w_ptr)

    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.maximum(xv, tl.zeros((), dtype=xv.dtype))
    yv = yv * w_val
    tl.store(out_ptr + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight):
        # Reference operator: x = relu(x); x = x * weight   (weight is a scalar tensor)
        out = torch.empty_like(x)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        # Grid covers every element exactly once via masked tail handling.
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)

        _relu_mul_scalar_kernel[(total_blocks,)](
            x, weight, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
