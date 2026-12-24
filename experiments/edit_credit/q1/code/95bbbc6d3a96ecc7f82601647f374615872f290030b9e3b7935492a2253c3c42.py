import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_where_min_kernel(ELEM, TEST, FILL, OUT,
                           M, N, TEST_LEN,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    elem_ptrs = ELEM + rm[:, None] * N + rn[None, :]
    elem = tl.load(elem_ptrs, mask=mask2d, other=0.0)

    # isin: OR over all test_elements values
    isin_mask = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)
    for k in range(TEST_LEN):
        tv = tl.load(TEST + k)
        isin_mask = isin_mask | (elem == tv)

    fill_ptrs = FILL + rm[:, None] * N + rn[None, :]
    fill = tl.load(fill_ptrs, mask=mask2d, other=0.0)
    filled = tl.where(isin_mask, fill, elem)

    # torch.minimum(filled, test_elements) with test_elements (N,) broadcast over rows
    tv_j = tl.load(TEST + rn, mask=mask_n, other=float('inf'))
    result = tl.minimum(filled, tv_j[None, :])

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape, fill_value):
        super().__init__()
        self.fill_value = fill_value
        self.test_elements = nn.Parameter(torch.randn(test_elements_shape))
        self.fill_tensor = nn.Parameter(torch.full(element_shape, fill_value))
        self._element_shape = tuple(element_shape)
        self._test_len = int(test_elements_shape[0])

    def forward(self, elements):
        M, N = self._element_shape
        out = torch.empty_like(elements)
        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_where_min_kernel[grid](
            elements, self.test_elements, self.fill_tensor, out,
            M, N, self._test_len,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
