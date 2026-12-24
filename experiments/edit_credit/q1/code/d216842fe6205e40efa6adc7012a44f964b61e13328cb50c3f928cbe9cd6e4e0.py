import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_where_minimum_kernel(
    elements_ptr,
    test_elements_ptr,
    fill_tensor_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    e_ptrs = elements_ptr + offs_m[:, None] * N + offs_n[None, :]
    elements = tl.load(e_ptrs, mask=mask2d, other=0.0)

    # isin: element equals any test element (loop over test elements, 1D only)
    isin = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)
    for k in range(0, N):
        tv = tl.load(test_elements_ptr + k)
        isin = isin | (elements == tv)

    fill_vals = tl.load(fill_tensor_ptr + offs_m[:, None] * N + offs_n[None, :],
                        mask=mask2d, other=0.0)
    filled = tl.where(isin, fill_vals, elements)

    # minimum(filled, test_elements) elementwise
    test_vals = tl.load(test_elements_ptr + offs_n)
    result = tl.minimum(filled, test_vals[None, :])

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape, fill_value):
        super().__init__()
        self.fill_value = fill_value
        self.test_elements = nn.Parameter(torch.randn(test_elements_shape))
        self.fill_tensor = nn.Parameter(torch.full(element_shape, fill_value))

    def forward(self, elements):
        M, N = elements.shape
        out = torch.empty_like(elements)
        BLOCK_M = 16
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_where_minimum_kernel[grid](
            elements,
            self.test_elements,
            self.fill_tensor,
            out,
            M,
            N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
