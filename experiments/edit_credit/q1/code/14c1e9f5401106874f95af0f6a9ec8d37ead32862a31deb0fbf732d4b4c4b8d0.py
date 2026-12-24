import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, Out, COLS, N):
    i = tl.arange(0, 64)
    mask = i < N
    vals = tl.load(X + i * COLS + i, mask=mask, other=0.0)
    result = (vals == float("-inf")).to(Out.dtype)
    tl.store(Out + i, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        _isneginf_diag_kernel[(1,)](x, out, cols, rows)
        return out
