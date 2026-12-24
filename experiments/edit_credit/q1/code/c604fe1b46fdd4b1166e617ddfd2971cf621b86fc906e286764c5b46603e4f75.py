import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(X, OUT, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float("-inf"))

    # Stable ascending argsort along the row.
    # rank_i = number of j with (x_j < x_i) or (x_j == x_i and j < i)
    # This is the ascending sort position of element i (stable).
    # out[rank_i] = relu(i - threshold)
    xi = x[:, None]
    xj = x[None, :]
    ii = offs[:, None]
    jj = offs[None, :]
    jvalid = jj < N
    less = xj < xi
    eq = (xj == xi) & (jj < ii)
    rank = tl.sum(((less | eq) & jvalid).to(tl.int32), axis=1)
    pos = rank.to(tl.int32)
    val = offs.to(tl.float32) - threshold
    val = tl.where(val > 0.0, val, 0.0)
    tl.store(OUT + base + pos, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.input_size = input_size
        self.relu_threshold = relu_threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _argsort_relu_kernel[(B,)](x, out, self.relu_threshold, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
