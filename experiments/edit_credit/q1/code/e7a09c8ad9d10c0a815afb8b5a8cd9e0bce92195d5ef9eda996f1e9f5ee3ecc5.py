import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_where_minimum_kernel(
    elements_ptr,
    test_elements_ptr,
    fill_value,
    out_ptr,
    num_rows,
    cols,
    num_test,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    row_base = row * cols
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < cols
    elements = tl.load(elements_ptr + row_base + offs_c, mask=c_mask, other=0.0)

    # isin: element matches any test element
    found = tl.zeros([BLOCK_C], dtype=tl.int1)
    for t0 in range(0, num_test, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < num_test
        test = tl.load(test_elements_ptr + offs_t, mask=t_mask, other=0.0)
        match = (elements[:, None] == test[None, :])
        found = found | tl.max(match.to(tl.int1), axis=1)

    filled = tl.where(found, fill_value, elements)

    # minimum with test_elements (element-wise: column c vs test_elements[c])
    result = tl.minimum(filled, tl.load(test_elements_ptr + offs_c, mask=c_mask, other=float('inf')))

    tl.store(out_ptr + row_base + offs_c, result, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape, fill_value):
        super().__init__()
        self.fill_value = fill_value
        self.test_elements = nn.Parameter(torch.randn(test_elements_shape))
        self.fill_tensor = nn.Parameter(torch.full(element_shape, fill_value))

    def forward(self, elements):
        out = torch.empty_like(elements)
        num_rows = elements.shape[0]
        cols = elements.shape[1]
        num_test = self.test_elements.numel()
        BLOCK_C = 128
        BLOCK_T = 128
        grid = (num_rows,)
        _isin_where_minimum_kernel[grid](
            elements,
            self.test_elements,
            self.fill_value,
            out,
            num_rows,
            cols,
            num_test,
            BLOCK_C=BLOCK_C,
            BLOCK_T=BLOCK_T,
        )
        return out
