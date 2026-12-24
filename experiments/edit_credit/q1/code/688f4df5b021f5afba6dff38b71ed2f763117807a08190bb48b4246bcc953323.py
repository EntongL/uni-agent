import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, result_ptr, threshold, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask)
    out = tl.where(x > threshold, x, 0.0)
    tl.store(result_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        result = torch.empty_like(x)
        rows, cols = x.shape
        _kernel[(rows,)](x, result, self.threshold, cols, BLOCK=128)
        return result
