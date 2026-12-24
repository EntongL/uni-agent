import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_expm1_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    # Single program: find all nonzero elements, compute their (row, col) indices,
    # then apply expm1 to each index component.
    # x is a 2D tensor of shape (rows, cols).
    # We iterate over all elements, and for each nonzero element at (r, c),
    # we write expm1(r) and expm1(c) to the output.
    #
    # Strategy: linearize the 2D index, find nonzeros, compute row/col from linear index.
    total = rows * cols
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    vals = tl.load(x_ptr + offs, mask=mask, other=0)
    nonzero_mask = (vals != 0) & mask
    # Compute row and col from linear index
    row_idx = offs // cols
    col_idx = offs % cols
    # Compact index: rank among nonzeros
    cumsum = tl.cumsum(nonzero_mask.to(tl.int32), axis=0)
    out_idx = cumsum - 1
    # expm1(x) = exp(x) - 1
    result_row = tl.exp(row_idx.to(tl.float32)) - 1.0
    result_col = tl.exp(col_idx.to(tl.float32)) - 1.0
    # Output is 2D: (n_nonzero, 2)
    # out[out_idx, 0] = result_row, out[out_idx, 1] = result_col
    tl.store(out_ptr + out_idx * 2, result_row, mask=nonzero_mask)
    tl.store(out_ptr + out_idx * 2 + 1, result_col, mask=nonzero_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape[0], x.shape[1]
        total = rows * cols
        # Count nonzeros to allocate output
        n_nonzero = torch.count_nonzero(x).item()
        if n_nonzero == 0:
            return torch.empty(0, 2, dtype=torch.float32, device=x.device)
        out = torch.empty(n_nonzero, 2, dtype=torch.float32, device=x.device)
        BLOCK = max(256, triton.next_power_of_2(total))
        _nonzero_expm1_kernel[(1,)](x, out, rows, cols, BLOCK=BLOCK)
        return out
