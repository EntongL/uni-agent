import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_where_minimum_kernel(elements_ptr, test_elements_ptr, fill_tensor_ptr, output_ptr,
                                num_test_elements, BLOCK_ELEMS: tl.constexpr, BLOCK_TEST: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a block of elements along the flattened (batch, 128) dimension
    # elements shape: (64, 128) = 8192 elements total
    # test_elements shape: (128,)

    # Load test_elements into registers
    # We need to check if each element is in test_elements
    # Load test_elements in blocks
    test_vals = tl.load(test_elements_ptr + tl.arange(0, BLOCK_TEST))

    # Process elements in blocks
    elem_offset = pid * BLOCK_ELEMS
    elem_idx = elem_offset + tl.arange(0, BLOCK_ELEMS)
    elem_mask = elem_idx < 8192  # total elements

    elems = tl.load(elements_ptr + elem_idx, mask=elem_mask, other=0.0)
    fill_vals = tl.load(fill_tensor_ptr + elem_idx, mask=elem_mask, other=0.0)

    # Check isin: for each element, check if it equals any test_element
    # elems shape: (BLOCK_ELEMS,), test_vals shape: (BLOCK_TEST,)
    # Compare: elems[:, None] == test_vals[None, :]
    comparison = (elems[:, None] == test_vals[None, :])
    # isin result: any match along test dimension
    isin_result = tl.max(tl.where(comparison, 1, 0), axis=1).to(tl.int32).to(tl.float32)

    # where(mask, fill_tensor, elements)
    filled = tl.where(isin_result == 1, fill_vals, elems)

    # minimum(filled_elements, test_elements)
    # test_elements is (128,), filled is (BLOCK_ELEMS,)
    # We need to broadcast test_elements to match filled's shape
    # filled shape is (BLOCK_ELEMS,), test_elements shape is (128,)
    # The original torch.minimum broadcasts: filled (64,128) vs test_elements (128,)
    # So test_elements is broadcast along the batch dimension

    # elem_idx is flattened index into (64, 128)
    # column index = elem_idx % 128
    col_idx = elem_idx % 128
    # Load the corresponding test_element for each column
    # But we need to do this per-element, so load test_elements[col_idx]
    # Since col_idx varies per element, we need a gather
    # Actually, let's just load test_elements for the relevant columns
    # col_idx ranges over 0..127 for each row of 128 elements

    # For each element in our block, the corresponding test_element is test_elements[col_idx]
    # We can compute this by loading from test_elements_ptr + col_idx
    test_for_elem = tl.load(test_elements_ptr + col_idx, mask=elem_mask, other=0.0)

    result = tl.minimum(filled, test_for_elem)

    tl.store(output_ptr + elem_idx, result, mask=elem_mask)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape, fill_value):
        super().__init__()
        self.fill_value = fill_value
        self.test_elements = nn.Parameter(torch.randn(test_elements_shape))
        self.fill_tensor = nn.Parameter(torch.full(element_shape, fill_value))

    def forward(self, elements):
        output = torch.empty_like(elements)
        total_elements = elements.numel()
        BLOCK_ELEMS = 128
        BLOCK_TEST = 128
        grid = (total_elements // BLOCK_ELEMS,)
        _isin_where_minimum_kernel[grid](
            elements, self.test_elements, self.fill_tensor, output,
            self.test_elements.shape[0],
            BLOCK_ELEMS=BLOCK_ELEMS, BLOCK_TEST=BLOCK_TEST,
        )
        return output
