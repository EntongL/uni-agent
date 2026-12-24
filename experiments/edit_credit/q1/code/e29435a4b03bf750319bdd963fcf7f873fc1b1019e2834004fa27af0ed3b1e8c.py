import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_where_minimum_kernel(
    elements_ptr,
    test_elements_ptr,
    fill_tensor_ptr,
    output_ptr,
    M,  # number of rows in elements
    N,  # number of columns in elements (= num test elements)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # Load elements tile: (BLOCK_M, BLOCK_N)
    elem_ptrs = elements_ptr + offs_m[:, None] * N + offs_n[None, :]
    elem_mask = mask_m[:, None] & mask_n[None, :]
    elems = tl.load(elem_ptrs, mask=elem_mask, other=0.0)

    # For isin: check if each elem[m,n] is in test_elements (size N)
    # We need to load all test_elements and compare
    # test_elements has N elements total
    # We'll loop over test_elements in chunks
    # For each element in the tile, check if it equals any test_element

    # Load test_elements as a 1D vector of size N
    # We need to compare each (m,n) element against all N test elements
    # This is expensive, so let's think of a better approach

    # Actually, since N=128 and BLOCK_N=128, we can load all test_elements at once
    # and do a broadcast comparison
    # test_elements: (N,)
    # elems: (BLOCK_M, BLOCK_N)
    # We need: for each m, is elems[m, :] in test_elements?
    # isin_result[m, n] = any(test_elements == elems[m, n])

    # Load test_elements
    te_offs = tl.arange(0, BLOCK_N)  # since N == BLOCK_N in our case
    te_mask = te_offs < N
    te = tl.load(test_elements_ptr + te_offs, mask=te_mask, other=0.0)  # (BLOCK_N,)

    # For each row m, we need to check if elems[m, n] is in te
    # This requires comparing elems[m, n] with all te values
    # Result: isin_mask[m, n] = OR over k of (elems[m, n] == te[k])

    # We can do this by: for each m, broadcast elems[m,:] and compare with te
    # But this is a 2D vs 1D comparison that needs reduction

    # Approach: loop over test element indices
    # isin_mask initialized to False
    isin_mask = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)
    for k in tl.range(0, N):
        te_k = tl.load(test_elements_ptr + k)
        # Compare each element in tile with te_k
        isin_mask = isin_mask | (elems == te_k)

    # Load fill_tensor tile
    fill_ptrs = fill_tensor_ptr + offs_m[:, None] * N + offs_n[None, :]
    fills = tl.load(fill_ptrs, mask=elem_mask, other=0.0)

    # where(mask, fill_tensor, elements)
    filled = tl.where(isin_mask, fills, elems)

    # minimum(filled, test_elements[j]) where test_elements broadcasts along rows
    # test_elements[j] for column j
    te_col = tl.load(test_elements_ptr + offs_n, mask=mask_n, other=0.0)  # (BLOCK_N,)
    result = tl.minimum(filled, te_col[None, :])

    # Store
    out_ptrs = output_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=elem_mask)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape, fill_value):
        super().__init__()
        self.fill_value = fill_value
        self.test_elements = nn.Parameter(torch.randn(test_elements_shape))
        self.fill_tensor = nn.Parameter(torch.full(element_shape, fill_value))
        self.element_shape = element_shape
        self.test_elements_shape = test_elements_shape

    def forward(self, elements):
        M, N = elements.shape
        output = torch.empty_like(elements)

        BLOCK_M = 64
        BLOCK_N = 128

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_where_minimum_kernel[grid](
            elements,
            self.test_elements,
            self.fill_tensor,
            output,
            M, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return output
