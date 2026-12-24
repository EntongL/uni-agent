import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, ROWS, COLS):
    idx = tl.program_id(0)
    v = tl.load(X + idx * COLS + idx)
    tl.store(Out + idx, (v == float('-inf')).to(tl.int8))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()

    def forward(self, x):
        rows, cols = x.shape[0], x.shape[1]
        n = rows if rows < cols else cols
        out = torch.empty(n, device=x.device, dtype=torch.bool)
        _isneginf_diag_kernel[(n,)](x, out, rows, cols)
        return out
