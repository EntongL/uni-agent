import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_softmax_kernel(x_ptr, out_ptr,
                            n_rows, n_cols,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    # Load the row of sigmoid outputs is done in two passes for stable softmax.
    # First compute sigmoid of raw values held row-major.
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(base + cols, mask=mask)
    sig = tl.sigmoid(x)

    # Softmax over the row.
    m = tl.max(sig, 0)
    shifted = tl.exp(sig - m)
    denom = tl.sum(shifted, 0)
    y = shifted / denom
    tl.store(out_ptr + row * n_cols + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _sigmoid_softmax_kernel[(n_rows,)](x, out, n_rows, n_cols,
                                           BLOCK_SIZE=BLOCK_SIZE)
        return out
