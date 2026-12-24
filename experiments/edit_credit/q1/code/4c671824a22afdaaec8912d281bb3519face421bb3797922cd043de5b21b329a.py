import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, COLS, ROWS):
    row = tl.program_id(0)
    if row < ROWS:
        i = row + tl.arange(0, 128)
        vals = tl.load(X + i * COLS + i, mask=i < COLS, other=0.0)
        result = vals == float("-inf")
        tl.store(Out + row, result.to(Out.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        _isneginf_diag_kernel[(rows,)](x, out, cols, rows)
        return out
