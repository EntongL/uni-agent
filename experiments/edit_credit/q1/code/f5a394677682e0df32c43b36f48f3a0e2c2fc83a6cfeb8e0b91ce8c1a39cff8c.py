import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=-float('inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    softmax = e / tl.sum(e, axis=0)
    result = tl.sum(softmax, axis=0) / N
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        # softmax along dim=1, then mean along dim=1 -> output shape [rows]
        rows = x.shape[0]
        N = x.shape[1]
        out = torch.empty(rows, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _softmax_mean_kernel[(rows,)](x, out, N, BLOCK=BLOCK)
        return out
