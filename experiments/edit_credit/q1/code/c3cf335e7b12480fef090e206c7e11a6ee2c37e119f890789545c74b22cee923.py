import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr, SUB: tl.constexpr):
    # x is (n_rows, n_cols). argsort along dim=1, then sin.
    # Each program handles one row.
    # Use sub-block comparisons to avoid large BLOCK x BLOCK tensors.
    row = tl.program_id(0)
    base = row * n_cols

    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0)

    # Compute ranks using sub-block comparisons
    # rank[j] = sum over all i of (vals[i] < vals[j] or (vals[i] == vals[j] and i < j))
    # Break into SUB-sized chunks for the "i" dimension
    ranks = tl.zeros((BLOCK,), dtype=tl.int32)

    for chunk in range(0, BLOCK, SUB):
        chunk_cols = chunk + tl.arange(0, SUB)
        chunk_mask = chunk_cols < n_cols
        chunk_vals = tl.load(x_ptr + base + chunk_cols, mask=chunk_mask, other=0.0)
        # chunk_vals: (SUB,), vals: (BLOCK,)
        # less[i, j] = chunk_vals[i] < vals[j]
        less = (chunk_vals[:, None] < vals[None, :]).to(tl.int32)  # (SUB, BLOCK)
        eq = (chunk_vals[:, None] == vals[None, :])
        # stable: chunk_vals[i] == vals[j] and chunk_cols[i] < cols[j]
        stable = (eq & (chunk_cols[:, None] < cols[None, :])).to(tl.int32)
        ranks += tl.sum(less + stable, axis=0)  # (BLOCK,)

    # Now ranks[j] gives the sorted position of element j
    # We need: out[base + ranks[j]] = sin(j)
    # Scatter store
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
        SUB = 32
        _argsort_sin_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK, SUB=SUB)
        return out
