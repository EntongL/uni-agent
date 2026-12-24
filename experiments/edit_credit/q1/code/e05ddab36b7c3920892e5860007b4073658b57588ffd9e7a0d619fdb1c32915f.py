import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_compute_kernel(
    x_ptr,
    elements_ptr,
    isin_out_ptr,
    M,
    N,
    E,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Compute isin for each element of x (flattened M*N) against elements (E)."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total

    x_vals = tl.load(x_ptr + offs, mask=mask, other=float('nan'))

    in_set = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    for e_start in range(0, E, BLOCK_E):
        e_offs = e_start + tl.arange(0, BLOCK_E)
        e_mask = e_offs < E
        e_vals = tl.load(elements_ptr + e_offs, mask=e_mask, other=float('nan'))
        # compare each x_val against each e_val
        # x_vals: (BLOCK_SIZE,), e_vals: (BLOCK_E,)
        # match: (BLOCK_SIZE, BLOCK_E)
        match = (x_vals[:, None] == e_vals[None, :])
        any_e = tl.max(match.to(tl.int32), axis=1)  # (BLOCK_SIZE,)
        in_set = in_set | (any_e.to(tl.int1))

    tl.store(isin_out_ptr + offs, in_set.to(tl.int32), mask=mask)


@triton.jit
def _any_reduce_kernel(
    isin_ptr,
    out_ptr,
    TOTAL,
    BLOCK_SIZE: tl.constexpr,
):
    """Reduce isin results to a single any scalar."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    vals = tl.load(isin_ptr + offs, mask=mask, other=0)
    local_max = tl.max(vals)
    # atomic-like: use a single program to avoid atomics, or store partials
    tl.store(out_ptr + pid, local_max)


@triton.jit
def _final_reduce_kernel(
    partial_ptr,
    out_ptr,
    NUM_PARTIAL,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM_PARTIAL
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
        total = M * N
        device = x.device

        x_c = x.contiguous().view(-1)
        elements_c = elements.contiguous()

        # Phase 1: compute isin for each element
        BLOCK_SIZE = 256
        BLOCK_E = 64
        num_blocks = triton.cdiv(total, BLOCK_SIZE)
        isin_buf = torch.zeros(total, dtype=torch.int32, device=device)

        _isin_compute_kernel[(num_blocks,)](
            x_c, elements_c, isin_buf,
            M, N, E,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_E=BLOCK_E,
        )

        # Phase 2: reduce to any
        REDUCE_BLOCK = 1024
        num_reduce = triton.cdiv(total, REDUCE_BLOCK)
        partials = torch.zeros(num_reduce, dtype=torch.int32, device=device)

        _any_reduce_kernel[(num_reduce,)](
            isin_buf, partials, total,
            BLOCK_SIZE=REDUCE_BLOCK,
        )

        # Phase 3: final scalar
        out = torch.zeros(1, dtype=torch.int32, device=device)
        FINAL_BLOCK = triton.next_power_of_2(num_reduce)
        if FINAL_BLOCK < 16:
            FINAL_BLOCK = 16
        _final_reduce_kernel[(1,)](
            partials, out, num_reduce,
            BLOCK_SIZE=FINAL_BLOCK,
        )

        result = out.reshape(()).to(torch.bool)
        return result
