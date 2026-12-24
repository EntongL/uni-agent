import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_row(x_ptr, y_ptr, N, clamp_val, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))
    x = tl.clamp(x, -clamp_val, clamp_val)
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(y_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        if x.dim() != 2 or self.softmax_dim != 1:
            xc = torch.clamp(x, min=-self.clamp_val, max=self.clamp_val)
            return torch.softmax(xc, dim=self.softmax_dim)
        M, N = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_row[(M,)](x, y, N, self.clamp_val, BLOCK_SIZE=BLOCK_SIZE)
        return y
