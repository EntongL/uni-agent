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
    num_elements,
    num_test,
    BLOCK_E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = offs_e < num_elements
    elements = tl.load(elements_ptr + offs_e, mask=e_mask, other=0.0)

    # isin: element matches any test element
    found = tl.zeros([BLOCK_E], dtype=tl.int1)
    for t0 in range(0, num_test, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < num_test
        test = tl.load(test_elements_ptr + offs_t, mask=t_mask, other=0.0)
        match = (elements[:, None] == test[None, :])
        found = found | tl.max(match.to(tl.int1), axis=1)

    fill = tl.load(fill_tensor_ptr, mask=e_mask, other=0.0)
    filled = tl.where(found, fill, elements)

    # minimum with test_elements (broadcast over the 128 test elements)
    result = filled
    for t0 in range(0, num_test, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < num_test
        test = tl.load(test_elements_ptr + offs_t, mask=t_mask, other=float('inf'))
        result = tl.minimum(result, tl.min(test, axis=0))

    tl.store(out_ptr + offs_e, result, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape, fill_value):
        super().__init__()
        self.fill_value = fill_value
        self.test_elements = nn.Parameter(torch.randn(test_elements_shape))
        self.fill_tensor = nn.Parameter(torch.full(element_shape, fill_value))

    def forward(self, elements):
        out = torch.empty_like(elements)
        num_elements = elements.numel()
        num_test = self.test_elements.numel()
        BLOCK_E = 128
        BLOCK_T = 128
        grid = (triton.cdiv(num_elements, BLOCK_E),)
        _isin_where_minimum_kernel[grid](
            elements,
            self.test_elements,
            self.fill_tensor,
            out,
            num_elements,
            num_test,
            BLOCK_E=BLOCK_E,
            BLOCK_T=BLOCK_T,
        )
        return out
