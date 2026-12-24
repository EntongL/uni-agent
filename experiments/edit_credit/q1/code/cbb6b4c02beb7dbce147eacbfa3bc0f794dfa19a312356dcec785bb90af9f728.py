import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(
    X_ptr, ELEM_ptr, OUT_ptr,
    M, N, NELEM,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total

    x_vals = tl.load(X_ptr + offs, mask=mask, other=0.0)

    # Check if any x_val equals 1 AND is in elements
    # First check x == 1
    x_is_one = (x_vals == 1.0).to(tl.int32)

    # For isin: check if x_val matches any element
    # Since x values are only 0 or 1 (integers stored as float),
    # we can check: does elements contain the value x_val?
    # We loop over elements in small chunks to avoid UB overflow
    found = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

    for e_start in range(0, NELEM):
        e_val = tl.load(ELEM_ptr + e_start)
        match = (x_vals == e_val).to(tl.int32)
        found = found | match

    result = x_is_one & found

    tl.store(OUT_ptr + offs, result.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        M, N = x.shape
        NELEM = self.elements.shape[0]
        total = M * N

        out = torch.empty((total,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _isin_logical_and_kernel[grid](
            x, self.elements, out,
            M, N, NELEM,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(M, N)
