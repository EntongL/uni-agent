import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_elu_row_kernel(X, OUT, ROWS, K, BLOCK_SIZE: tl.constexpr):
    """
    Each program handles one row of the 2D input.
    x shape: (ROWS, BLOCK_SIZE) where BLOCK_SIZE >= K and == original last dim.
    We extract top-K values from the row (sorted descending) and apply ELU.
    """
    row_idx = tl.program_id(0)
    row_ptr = X + row_idx * BLOCK_SIZE

    # Load the full row
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(row_ptr + offs)

    # Iteratively extract top-K max values
    # Store results into OUT[row_idx * K + i]
    out_row_ptr = OUT + row_idx * K

    for i in range(K):
        m = tl.max(vals, 0)
        # ELU: x if x > 0 else exp(x) - 1
        elu_m = tl.where(m > 0, m, tl.exp(m) - 1.0)
        tl.store(out_row_ptr + i, elu_m)
        # Mask out all occurrences of the current max
        vals = tl.where(vals == m, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        ROWS, COLS = x_c.shape
        K = self.k
        out = torch.empty(ROWS, K, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(COLS)

        _topk_elu_row_kernel[(ROWS,)](x_c, out, ROWS, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
