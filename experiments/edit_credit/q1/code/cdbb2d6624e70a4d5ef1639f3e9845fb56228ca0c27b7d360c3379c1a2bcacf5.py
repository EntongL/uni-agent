import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_isin_kernel(
    X_ptr, VALUES_ptr, OUT_ptr,
    total_elements, VALUES_N,
    BLOCK_SIZE: tl.constexpr,
    BV: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    # Load x elements (flattened 1D view of 2D tensor)
    x = tl.load(X_ptr + offs, mask=mask, other=0.0)  # (BLOCK_SIZE,)

    # SiLU: x * sigmoid(x)
    silu_x = x / (1.0 + tl.exp(-x))  # (BLOCK_SIZE,)

    # Load all values at once (BV is power of 2 >= VALUES_N)
    offs_v = tl.arange(0, BV)
    v_mask = offs_v < VALUES_N
    vals = tl.load(VALUES_ptr + offs_v, mask=v_mask, other=float('inf'))  # (BV,)

    # Compare: (BLOCK_SIZE, 1) == (1, BV) -> (BLOCK_SIZE, BV)
    cmp_2d = (silu_x[:, None] == vals[None, :])  # (BLOCK_SIZE, BV) bool

    # Reduce: max along axis=1 to get "any" -> (BLOCK_SIZE,)
    # Convert to int8 first to avoid issues with bool reduction
    match_any = tl.max(cmp_2d.to(tl.int8), axis=1)  # (BLOCK_SIZE,) int8
    result = match_any != 0  # (BLOCK_SIZE,) bool

    tl.store(OUT_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        VALUES_N = values.shape[0]
        total_elements = M * N

        BLOCK_SIZE = 32
        BV = triton.next_power_of_2(VALUES_N)

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _silu_isin_kernel[grid](
            x, values, out,
            total_elements, VALUES_N,
            BLOCK_SIZE=BLOCK_SIZE,
            BV=BV,
        )
        return out
