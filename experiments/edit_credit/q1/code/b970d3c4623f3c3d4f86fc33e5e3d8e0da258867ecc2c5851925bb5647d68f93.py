import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      total_elements, N, KV,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    # Load x elements (flat)
    x = tl.load(X_ptr + offs, mask=mask, other=0.0)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))

    # Loop over KV values scalar-by-scalar to check membership
    # result starts as all zeros
    result = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    for kv_i in range(0, KV):
        val = tl.load(VALUES_ptr + kv_i)
        match = (silu_x == val).to(tl.int32)
        result = result + match  # accumulate; any match gives >=1

    # Clamp to 0/1
    result = (result > 0).to(tl.int32)

    tl.store(OUT_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        KV = values.shape[0]
        total_elements = M * N
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _silu_isin_kernel[grid](
            x, values, out,
            total_elements, N, KV,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
