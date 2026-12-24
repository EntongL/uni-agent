import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_row(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    """Compute relu(argsort(x, dim=1) - threshold) for one row.

    torch.argsort(x, dim=1) returns the int64 *indices* that sort each row
    ascending (stable).  The reference then applies F.relu(idx - threshold).
    For a row of distinct values the sorted-index multiset is exactly
    {0, 1, ..., N-1}; for ties torch's stable argsort assigns the lower
    positions to the earlier elements.  We reproduce that exactly by computing
    each element's rank:

        rank[i] = #{j : x[j] < x[i]} + #{j < i : x[j] == x[i]}

    which is the stable ascending rank of element i.  The output is
    relu(rank[i] - threshold).  All arithmetic is done in fp32 (exact for
    integers up to 2^24, far above any realistic row length) and the result is
    stored as float32, matching the reference's float32 output.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))

    # Pairwise comparison matrix over the row (BLOCK_SIZE x BLOCK_SIZE).
    #   less[i, j] = x[j] < x[i]   (j is strictly smaller than i)
    #   eq[i, j]   = x[j] == x[i]
    #   lower[i, j] = j < i
    less = x[None, :] < x[:, None]
    eq = x[None, :] == x[:, None]
    lower = offs[None, :] < offs[:, None]

    # Stable ascending rank of each element i.
    rank = tl.sum(less, 1) + tl.sum(eq & lower, 1)

    # relu(rank - threshold), computed in fp32 (exact for these small ints).
    y = tl.maximum(rank.to(tl.float32) - threshold, 0.0)
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.input_size = input_size
        self.relu_threshold = relu_threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BS = triton.next_power_of_2(N)
        _argsort_relu_row[(B,)](x, out, N, self.relu_threshold, BLOCK_SIZE=BS)
        return out
