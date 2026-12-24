import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_partial_kernel(
    x_ptr,
    elements_ptr,
    partial_ptr,
    M,
    N,
    E,
    TOTAL,
    BLOCK_X: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """
    Each program handles BLOCK_X elements of x (flattened).
    For each, checks membership in elements (size E).
    Stores per-program max (0 or 1) into partial_ptr[pid].
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_X
    x_offs = block_start + tl.arange(0, BLOCK_X)
    x_mask = x_offs < TOTAL

    x_vals = tl.load(x_ptr + x_offs, mask=x_mask, other=float('nan'))

    found_any = tl.zeros((BLOCK_X,), dtype=tl.int32)

    for e_start in range(0, E, BLOCK_E):
        e_offs = e_start + tl.arange(0, BLOCK_E)
        e_mask = e_offs < E
        e_vals = tl.load(elements_ptr + e_offs, mask=e_mask, other=float('nan'))

        # (BLOCK_X, BLOCK_E) - small enough for NPU
        eq = (x_vals[:, None] == e_vals[None, :]).to(tl.int32)
        row_max = tl.max(eq, axis=1)  # (BLOCK_X,)
        found_any = tl.maximum(found_any, row_max)

    block_max = tl.max(found_any, axis=0)
    tl.store(partial_ptr + pid, block_max)


@triton.jit
def _reduce_final_kernel(
    partial_ptr,
    out_ptr,
    NUM_P,
    BLOCK_P: tl.constexpr,
):
    """Reduce partial results to final scalar."""
    offs = tl.arange(0, BLOCK_P)
    mask = offs < NUM_P
    vals = tl.load(partial_ptr + offs, mask=mask, other=0)
    result = tl.max(vals)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self._input_shape = input_shape
        self._elements_shape = elements_shape

    def forward(self, x, elements):
        M, N = x.shape
        E = elements.shape[0]
        TOTAL = M * N
        device = x.device

        x_flat = x.contiguous().view(-1)
        elements_c = elements.contiguous()

        BLOCK_X = 32
        BLOCK_E = 16
        num_blocks = triton.cdiv(TOTAL, BLOCK_X)

        partial = torch.zeros(num_blocks, dtype=torch.int32, device=device)
        out = torch.zeros(1, dtype=torch.int32, device=device)

        _isin_partial_kernel[(num_blocks,)](
            x_flat, elements_c, partial,
            M, N, E, TOTAL,
            BLOCK_X=BLOCK_X,
            BLOCK_E=BLOCK_E,
        )

        BLOCK_P = triton.next_power_of_2(num_blocks)
        if BLOCK_P < 16:
            BLOCK_P = 16
        _reduce_final_kernel[(1,)](
            partial, out, num_blocks,
            BLOCK_P=BLOCK_P,
        )

        result = out.reshape(()).to(torch.bool)
        return result
