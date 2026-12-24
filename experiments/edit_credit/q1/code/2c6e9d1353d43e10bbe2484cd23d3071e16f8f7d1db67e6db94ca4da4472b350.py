import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(X, OUT, threshold, N, BLOCK_SIZE: tl.constexpr,
                         CHUNK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float("-inf"))

    # Stable ascending argsort along the row.
    # For each element i, rank_i = #{ j : (x_j < x_i) or (x_j == x_i and j < i) }
    # is its ascending sort position.  We compute ranks in CHUNK-row tiles and
    # scatter-store out[rank_i] = relu(i - threshold) directly (no gather).
    for c in tl.static_range(0, BLOCK_SIZE, CHUNK):
        ci = c + tl.arange(0, CHUNK)
        cmask = ci < N
        xi = tl.load(X + base + ci, mask=cmask, other=float("-inf"))
        # (CHUNK, BLOCK_SIZE) comparison against every element j
        less = x[None, :] < xi[:, None]
        eq = (x[None, :] == xi[:, None]) & (offs[None, :] < ci[:, None])
        rank = tl.sum(((less | eq) & mask[None, :]).to(tl.int32), axis=1)  # (CHUNK,)
        val = ci.to(tl.float32) - threshold
        val = tl.where(val > 0.0, val, 0.0)
        tl.store(OUT + base + rank, val, mask=cmask)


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
        _argsort_relu_kernel[(B,)](x, out, self.relu_threshold, N,
                                   BLOCK_SIZE=BLOCK_SIZE, CHUNK=16)
        return out
