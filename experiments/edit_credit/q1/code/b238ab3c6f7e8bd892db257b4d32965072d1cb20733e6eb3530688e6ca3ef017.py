import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=-float('inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    result = tl.sum(e, axis=0) / tl.sum(e, axis=0)
    # mean of softmax = sum(softmax)/N = 1/N
    result = tl.sum(e, axis=0) / tl.sum(e, axis=0)
    out_val = 1.0 / N
    tl.store(Out + row, out_val)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 1:
            rows, n = x.shape
            out = torch.empty(rows, device=x.device, dtype=x.dtype)
            _softmax_mean_kernel[(rows,)](x, out, n, BLOCK=32)
            return out
        else:
            # generic fallback for other dims: move dim to last
            y = x.movedim(self.dim, -1)
            n = y.shape[-1]
            shape = y.shape
            flat = y.reshape(-1, n)
            rows = flat.shape[0]
            out = torch.empty(rows, device=x.device, dtype=x.dtype)
            _softmax_mean_kernel[(rows,)](flat, out, n, BLOCK=triton.next_power_of_2(n))
            return out.reshape(shape[:-1])
