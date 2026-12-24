import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_expm1_kernel(x_ptr, out_ptr, count_ptr, rows, cols, BLOCK: tl.constexpr):
    # Single program: find all nonzero elements, compute their (row, col) indices,
    # then apply expm1 to each index component.
    total = rows * cols
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    vals = tl.load(x_ptr + offs, mask=mask, other=0)
    nonzero_mask = (vals != 0) & mask
    row_idx = offs // cols
    col_idx = offs % cols
    cumsum = tl.cumsum(nonzero_mask.to(tl.int32), axis=0)
    out_idx = cumsum - 1
    result_row = tl.exp(row_idx.to(tl.float32)) - 1.0
    result_col = tl.exp(col_idx.to(tl.float32)) - 1.0
    tl.store(out_ptr + out_idx * 2, result_row, mask=nonzero_mask)
    tl.store(out_ptr + out_idx * 2 + 1, result_col, mask=nonzero_mask)
    # Store the count of nonzeros
    cnt = tl.sum(nonzero_mask.to(tl.int32))
    tl.store(count_ptr, cnt)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape[0], x.shape[1]
        total = rows * cols
        # Allocate max possible output size (all elements could be nonzero)
        out = torch.empty(total, 2, dtype=torch.float32, device=x.device)
        count = torch.empty(1, dtype=torch.int32, device=x.device)
        BLOCK = max(256, triton.next_power_of_2(total))
        _nonzero_expm1_kernel[(1,)](x, out, count, rows, cols, BLOCK=BLOCK)
        n_nonzero = count.item()
        return out[:n_nonzero]
