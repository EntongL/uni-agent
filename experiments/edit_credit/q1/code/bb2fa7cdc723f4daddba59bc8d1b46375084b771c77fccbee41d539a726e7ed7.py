import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(elements, test_elements, out,
                 num_rows, num_cols, num_test,
                 BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr, BLOCK_TEST: tl.constexpr):
    row_start = tl.program_id(0)
    col_start = tl.program_id(1)

    row_offsets = row_start * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col_offsets = col_start * BLOCK_COLS + tl.arange(0, BLOCK_COLS)

    row_mask = row_offsets < num_rows
    col_mask = col_offsets < num_cols

    elem_block_ptrs = elements + row_offsets[:, None] * num_cols + col_offsets[None, :]
    elem_mask = row_mask[:, None] & col_mask[None, :]
    elem_vals = tl.load(elem_block_ptrs, mask=elem_mask, other=0)

    found = tl.zeros((BLOCK_ROWS, BLOCK_COLS), dtype=tl.int1)
    for test_start in tl.range(0, num_test, BLOCK_TEST):
        test_offsets = test_start + tl.arange(0, BLOCK_TEST)
        test_mask = test_offsets < num_test
        test_vals = tl.load(test_elements + test_offsets, mask=test_mask, other=0)
        # compare each elem to each test val
        match = (elem_vals[:, :, None] == test_vals[None, None, :])
        found |= tl.max(match.to(tl.int1), 2)

    out_ptrs = out + row_offsets[:, None] * num_cols + col_offsets[None, :]
    tl.store(out_ptrs, found, mask=elem_mask)


class ModelNew(nn.Module):
    def __init__(self, element_shape, test_elements_shape):
        super().__init__()
        self.element_shape = element_shape
        self.test_elements_shape = test_elements_shape

    def forward(self, elements, test_elements):
        num_rows, num_cols = elements.shape
        num_test = test_elements.shape[0]
        out = torch.empty((num_rows, num_cols), dtype=torch.bool, device=elements.device)

        BLOCK_ROWS = 16
        BLOCK_COLS = 32
        BLOCK_TEST = 32

        grid = (triton.cdiv(num_rows, BLOCK_ROWS), triton.cdiv(num_cols, BLOCK_COLS))
        _isin_kernel[grid](elements, test_elements, out,
                           num_rows, num_cols, num_test,
                           BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS, BLOCK_TEST=BLOCK_TEST)
        return out
