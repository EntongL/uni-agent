import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, dim, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the full row of length N
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=-float('inf'))
    # softmax along the row
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp_sum = tl.sum(exp, axis=0)
    softmax = exp / exp_sum
    result = tl.sum(softmax, axis=0) / N
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        # softmax along dim, then mean along dim
        # input is [batch, features], dim=1
        if self.dim == 1:
            batch, N = x.shape
            out = torch.empty(batch, device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(N)
            _softmax_mean_kernel[(batch,)](x, out, self.dim, N, BLOCK=BLOCK)
            return out
        else:
            # fallback for other dims (not expected)
            return torch.mean(torch.softmax(x, dim=self.dim), dim=self.dim)
