import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(
    X_ptr, ELEM_ptr, OUT_ptr,
    M, N, NELEM,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # For each element in x_tile, check if it equals any element in ELEM
    # We loop over elements in chunks
    isin_result = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)

    for e_start in range(0, NELEM, BLOCK_E):
        offs_e = e_start + tl.arange(0, BLOCK_E)
        mask_e = offs_e < NELEM
        e_vals = tl.load(ELEM_ptr + offs_e, mask=mask_e, other=0.0)
        # Compare: x_tile[m,n] == e_vals[e] for any e
        # x_tile: [BLOCK_M, BLOCK_N, 1], e_vals: [1, 1, BLOCK_E]
        match = (x_tile[:, :, None] == e_vals[None, None, :]).to(tl.int32)
        # Any over e dimension
        any_match = tl.max(match, axis=2)  # [BLOCK_M, BLOCK_N]
        isin_result = isin_result | any_match

    x_eq_1 = (x_tile == 1.0).to(tl.int32)
    result = x_eq_1 & isin_result

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result.to(tl.float32), mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        M, N = x.shape
        NELEM = self.elements.shape[0]

        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_E = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_logical_and_kernel[grid](
            x, self.elements, out,
            M, N, NELEM,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_E=BLOCK_E,
        )
        return out
