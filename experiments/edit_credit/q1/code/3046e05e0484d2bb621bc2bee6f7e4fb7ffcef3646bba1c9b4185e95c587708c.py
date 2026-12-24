import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    # x is (n_rows, n_cols). argsort along dim=1, then sin.
    # Each program handles one row.
    row = tl.program_id(0)
    base = row * n_cols

    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0)

    # Compute argsort ranks:
    # rank[j] = number of i where vals[i] < vals[j] + number of i where vals[i]==vals[j] and i < j
    vals_col = vals[:, None]  # (BLOCK, 1)
    vals_row = vals[None, :]  # (1, BLOCK)

    less = (vals_col < vals_row).to(tl.int32)  # (BLOCK, BLOCK)
    eq = (vals_col == vals_row)
    idx = tl.arange(0, BLOCK)
    stable = (eq & (idx[:, None] < idx[None, :])).to(tl.int32)

    ranks = tl.sum(less + stable, axis=0)  # (BLOCK,) - rank of each element

    # Scatter: out[base + ranks[j]] = j, then apply sin
    # ranks is a permutation of 0..n_cols-1
    result_vals = tl.sin(cols.to(tl.float32))
    tl.store(out_ptr + base + ranks, result_vals, mask=ranks < n_cols)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows, n_cols), dtype=torch.float32, device=x.device)
        BLOCK = triton.next_power_of_2(n_cols)
        _argsort_sin_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
