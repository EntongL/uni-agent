import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(
    x_ptr,
    elements_ptr,
    out_ptr,
    M,
    N,
    E,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_m = tl.program_id(0)

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    e_offsets = tl.arange(0, BLOCK_E)

    any_found = tl.zeros((BLOCK_M,), dtype=tl.int1)

    for n_start in range(0, N, BLOCK_N):
        n_off = n_start + tl.arange(0, BLOCK_N)
        n_mask_n = n_off < N

        x_ptrs = x_ptr + m_offsets[:, None] * N + n_off[None, :]
        x_mask2 = (m_offsets[:, None] < M) & (n_mask_n[None, :])
        x_tile = tl.load(x_ptrs, mask=x_mask2, other=float('nan'))

        for e_start in range(0, E, BLOCK_E):
            e_off = e_start + tl.arange(0, BLOCK_E)
            e_mask_t = e_off < E
            e_ptrs = elements_ptr + e_off
            e_tile = tl.load(e_ptrs, mask=e_mask_t, other=float('nan'))

            match = (x_tile[:, :, None] == e_tile[None, None, :])
            row_match = tl.max(tl.max(match.to(tl.int1), axis=2), axis=1)
            any_found = any_found | row_match

    row_any = tl.max(any_found.to(tl.int32), axis=0)
    tl.store(out_ptr + pid_m, row_any)


@triton.jit
def _reduce_scalar_kernel(
    partial_ptr,
    out_ptr,
    NUM_PARTIAL,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM_PARTIAL
    vals = tl.load(partial_ptr + offs, mask=mask, other=0)
    result = tl.max(vals)
    tl.store(out_ptr, result.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self._input_shape = input_shape
        self._elements_shape = elements_shape

    def forward(self, x, elements):
        M, N = x.shape
        E = elements.shape[0]
        device = x.device

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_E = 32

        num_m_blocks = triton.cdiv(M, BLOCK_M)

        partial = torch.zeros(num_m_blocks, dtype=torch.int32, device=device)
        out = torch.zeros(1, dtype=torch.int32, device=device)

        x_c = x.contiguous()
        elements_c = elements.contiguous()

        _isin_any_kernel[(num_m_blocks,)](
            x_c, elements_c, partial,
            M, N, E,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_E=BLOCK_E,
        )

        REDUCE_BLOCK = triton.next_power_of_2(num_m_blocks)
        if REDUCE_BLOCK < 16:
            REDUCE_BLOCK = 16
        _reduce_scalar_kernel[(1,)](
            partial, out, num_m_blocks,
            BLOCK_SIZE=REDUCE_BLOCK,
        )

        result = out.reshape(()).to(torch.bool)
        return result
