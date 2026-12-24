import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, COLS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK
    i = tl.arange(0, BLOCK)
    vals = tl.load(X + (rows + i) * COLS + (rows + i))
    result = vals == float("-inf")
    tl.store(Out + rows + i, result.to(Out.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        _isneginf_diag_kernel[(1,)](x, out, cols, BLOCK=rows)
        return out
