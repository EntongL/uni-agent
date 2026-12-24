import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_where_minimum_kernel(elements_ptr, test_elements_ptr, fill_tensor_ptr, out_ptr,
                               numel_elements, numel_test, BLOCK_E: tl.constexpr,
                               BLOCK_T: tl.constexpr):
    # elements: (batch, 128) contiguous -> numel_elements
    # test_elements: (128,)
    # fill_tensor: same shape as elements
    # result[i] = min( where(isin(elements[i], test_elements), fill_tensor[i], elements[i]), test_elements )
    # test_elements broadcast over batch dim: result[b, c] uses test_elements[c]
    # We process elements in tiles of BLOCK_E along flattened index.
    # For each element at flat index e, batch b = e // 128, col c = e % 128.
    # isin: check if elements[e] equals any test_elements value.
    # Since test_elements is (128,), we load it and compare.

    pid = tl.program_id(0)
    e_start = pid * BLOCK_E
    e_off = e_start + tl.arange(0, BLOCK_E)
    e_mask = e_off < numel_elements

    elems = tl.load(elements_ptr + e_off, mask=e_mask, other=0.0)

    # column index for each element (for test_elements broadcast and fill_tensor)
    # elements shape is (batch, 128), so col = e_off % 128
    col = e_off % 128

    # Load test_elements (128 values) and check isin
    # For each element, check if it's in test_elements
    # test_elements is 128 values, load them all
    t_off = tl.arange(0, BLOCK_T)
    t_mask = t_off < numel_test
    test_vals = tl.load(test_elements_ptr + t_off, mask=t_mask, other=0.0)

    # isin: for each element, check if any test_val equals it
    # elems: (BLOCK_E,), test_vals: (BLOCK_T,)
    # compare: (BLOCK_E, BLOCK_T)
    compare = elems[:, None] == test_vals[None, :]
    isin_mask = tl.max(compare.to(tl.int32), axis=1).to(tl.bool)  # (BLOCK_E,)

    # fill_tensor has same shape as elements, so index by e_off
    fill_vals = tl.load(fill_tensor_ptr + e_off, mask=e_mask, other=0.0)

    # where(mask, fill_tensor, elements)
    filled = tl.where(isin_mask, fill_vals, elems)

    # minimum with test_elements broadcast: test_elements[col]
    # col is (BLOCK_E,), need to gather test_elements[col]
    # Since test_elements is only 128 elements and col is in [0, 128),
    # we can use a different approach: reload test_elements at the right index
    # Actually, test_elements[col] where col = e_off % 128
    # We already have test_vals loaded as (BLOCK_T,) = (128,)
    # We need to index into it by col. Since BLOCK_T == 128 and col < 128,
    # we can do a gather. But Triton doesn't support arbitrary gather easily.
    # Alternative: since the output is (batch, 128) and test_elements is (128,),
    # the minimum is element-wise along the last dim.
    # result[b, c] = min(filled[b, c], test_elements[c])
    # So we need test_elements[col] for each element.
    # Since col = e_off % 128 and test_elements has 128 elements,
    # we can compute this by loading test_elements at index col.
    # But col varies per element in the tile. Let's just load it directly.
    te_at_col = tl.load(test_elements_ptr + col, mask=e_mask, other=0.0)

    result = tl.minimum(filled, te_at_col)
    tl.store(out_ptr + e_off, result, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape, fill_value):
        super().__init__()
        self.fill_value = fill_value
        self.test_elements = nn.Parameter(torch.randn(test_elements_shape))
        self.fill_tensor = nn.Parameter(torch.full(element_shape, fill_value))

    def forward(self, elements):
        out = torch.empty_like(elements)
        numel_elements = elements.numel()
        numel_test = self.test_elements.numel()
        BLOCK_E = 128
        BLOCK_T = 128
        grid = (triton.cdiv(numel_elements, BLOCK_E),)
        _isin_where_minimum_kernel[grid](
            elements, self.test_elements, self.fill_tensor, out,
            numel_elements, numel_test,
            BLOCK_E=BLOCK_E, BLOCK_T=BLOCK_T,
        )
        return out
