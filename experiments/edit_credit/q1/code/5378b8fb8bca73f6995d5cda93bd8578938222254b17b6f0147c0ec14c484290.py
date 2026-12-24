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

    # Stable ascending argsort along the row, computed with O(N) temporaries.
    # For each element i, its ascending sort position (rank) is the number of
    # j with (x_j < x_i) or (x_j == x_i and j < i).  We then write
    # out[rank_i] = relu(i - threshold).
    for i in tl.static_range(BLOCK_SIZE):
        xi = tl.sum(tl.where(offs == i, x, 0.0))
        less = tl.sum((x < xi).to(tl.int32))
        eq_before = tl.sum(((x == xi) & (offs < i)).to(tl.int32))
        pos = less + eq_before
        val = i - threshold
        val = tl.where(val > 0.0, val, 0.0)
        tl.store(OUT + base + pos, val)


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
