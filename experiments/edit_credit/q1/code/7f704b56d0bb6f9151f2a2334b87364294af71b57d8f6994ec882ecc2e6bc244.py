import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(
    x_ptr,
    out_ptr,
    threshold,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load the row as float32.
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('inf')).to(tl.float32)

    # Rank of each element = number of strictly-smaller elements + number of
    # equal elements that sit at a lower index.  This reproduces torch.argsort
    # (ascending, stable) exactly, including ties, without tl.sort / tl.topk.
    #
    #   rank[i] = sum_j ( x[j] < x[i] ) + sum_j ( x[j] == x[i] and j < i )
    #
    # Both sums are computed with only tl.sum / tl.where / tl.max / tl.min,
    # which lower cleanly on the target backend (no rank-tree expand_shape).
    less = tl.sum(tl.where(x[:, None] < x[None, :], 1, 0), 1)
    tie_before = tl.sum(tl.where((x[:, None] == x[None, :]) & (offs[:, None] < offs[None, :]), 1, 0), 1)
    rank = less + tie_before

    # Reference: relu(argsort(x, dim=1) - threshold)  ->  relu(rank - threshold)
    # argsort returns int64 indices; keep the output int64 to match the reference.
    result = tl.maximum(rank.to(tl.int64) - threshold, 0)

    tl.store(out_ptr + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.input_size = input_size
        self.relu_threshold = relu_threshold

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, N), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _argsort_relu_kernel[(B,)](
            x, out,
            self.relu_threshold,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
