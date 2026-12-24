import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_kernel(x_ptr, count_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Load x and count nonzero elements."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x_vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    nz = (x_vals != 0.0).to(tl.int32)
    cnt = tl.sum(nz)
    tl.atomic_add(count_ptr, cnt)


@triton.jit
def _nonzero_isinf_fused_1d(x_ptr, out_ptr, slot_counter, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    """For 1D input: for each nonzero element, write isinf(flat_index) = False to output.
    Output size = n_nonzero (1D case: ndim=1, so N*1 = N)."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x_vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    is_nz = (x_vals != 0.0) & mask

    # isinf on integer index: always False. Compute using the index value.
    idx = offs.to(tl.int64)
    # For int64, isinf is: value is +inf or -inf. No int64 value satisfies this.
    # Express as: (idx == idx) & (idx * 0 == 0) & False  -> just use a tautological False
    # Better: check if bit pattern matches inf (impossible for int)
    result = (idx > 9223372036854775807) | (idx < -9223372036854775808)
    # Always False for valid int64

    # Compaction via cumsum + atomic
    nz_int = is_nz.to(tl.int32)
    inclusive_cs = tl.cumsum(nz_int, 0)
    local_rank = (inclusive_cs - 1) * nz_int
    local_total = tl.sum(nz_int)
    block_base = tl.atomic_add(slot_counter, local_total)
    global_slot = block_base + local_rank

    tl.store(out_ptr + global_slot, result, mask=is_nz)


@triton.jit
def _nonzero_isinf_fused_2d(x_ptr, out_ptr, slot_counter, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    """For 2D input: for each nonzero element, write 2 copies of False to output.
    Output layout: nonzero j writes to out[2*j] and out[2*j+1]."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x_vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    is_nz = (x_vals != 0.0) & mask

    idx = offs.to(tl.int64)
    result = (idx > 9223372036854775807) | (idx < -9223372036854775808)

    nz_int = is_nz.to(tl.int32)
    inclusive_cs = tl.cumsum(nz_int, 0)
    local_rank = (inclusive_cs - 1) * nz_int
    local_total = tl.sum(nz_int)
    block_base = tl.atomic_add(slot_counter, local_total)
    global_slot = block_base + local_rank

    # Write 2 bool values per nonzero (ndim=2)
    tl.store(out_ptr + global_slot * 2, result, mask=is_nz)
    tl.store(out_ptr + global_slot * 2 + 1, result, mask=is_nz)


@triton.jit
def _nonzero_isinf_fused_nd(x_ptr, out_ptr, slot_counter, n_elements, ndim,
                            BLOCK_SIZE: tl.constexpr):
    """For ND input (ndim>=3): for each nonzero element, write ndim copies of False."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x_vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    is_nz = (x_vals != 0.0) & mask

    idx = offs.to(tl.int64)
    result = (idx > 9223372036854775807) | (idx < -9223372036854775808)

    nz_int = is_nz.to(tl.int32)
    inclusive_cs = tl.cumsum(nz_int, 0)
    local_rank = (inclusive_cs - 1) * nz_int
    local_total = tl.sum(nz_int)
    block_base = tl.atomic_add(slot_counter, local_total)
    global_slot = block_base + local_rank

    # Write ndim bool values per nonzero using a runtime loop
    for d in range(ndim):
        tl.store(out_ptr + global_slot * ndim + d, result, mask=is_nz)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        ndim = x.dim()
        n_elements = x.numel()
        x_flat = x.contiguous().view(-1)
        device = x.device

        # Pass 1: count nonzeros
        count_buf = torch.zeros(1, dtype=torch.int32, device=device)
        BLOCK_SIZE_COUNT = 1024
        grid_count = (triton.cdiv(n_elements, BLOCK_SIZE_COUNT),)
        _count_nonzero_kernel[grid_count](x_flat, count_buf, n_elements, BLOCK_SIZE=BLOCK_SIZE_COUNT)
        n_nonzero = count_buf.item()

        total_out = n_nonzero * ndim
        out = torch.empty(total_out, dtype=torch.bool, device=device)

        if total_out > 0:
            slot_counter = torch.zeros(1, dtype=torch.int32, device=device)
            BLOCK_SIZE_FUSED = 128
            grid_fused = (triton.cdiv(n_elements, BLOCK_SIZE_FUSED),)

            if ndim == 1:
                _nonzero_isinf_fused_1d[grid_fused](x_flat, out, slot_counter, n_elements,
                                                     BLOCK_SIZE=BLOCK_SIZE_FUSED)
            elif ndim == 2:
                _nonzero_isinf_fused_2d[grid_fused](x_flat, out, slot_counter, n_elements,
                                                     BLOCK_SIZE=BLOCK_SIZE_FUSED)
            else:
                _nonzero_isinf_fused_nd[grid_fused](x_flat, out, slot_counter, n_elements, ndim,
                                                     BLOCK_SIZE=BLOCK_SIZE_FUSED)

        return out
