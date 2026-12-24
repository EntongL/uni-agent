import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:  relu(argsort(x, dim=1) - threshold)
#
# torch.argsort(x, dim=1) is ascending and stable, so the rank of element i is
#     rank[i] = #{ j : x[j] < x[i] }  +  #{ j < i : x[j] == x[i] }
# and the output is relu(rank - threshold) with an int64 dtype (argsort indices).
#
# The rank is an O(N^2) all-pairs comparison.  On this NPU (BiShengIR) backend
# the on-chip (UB) budget is ~1.57M bits, so the full N x N matrix overflows it
# ("ub overflow") and tl.sort / tl.topk are rejected (rank-tree expand_shape).
# We therefore compute the rank by chunking the comparison: each iteration
# broadcasts a small (BLOCK_SIZE x CHUNK) matrix.  With CHUNK = 32 that matrix is
# 512 x 32 = 16384 elements = 1.57M bits, which fits the UB budget.  Only
# tl.load / tl.sum / tl.where / tl.max / tl.min are used (no sort / topk).


@triton.jit
def _argsort_relu_kernel(
    x_ptr,
    out_ptr,
    threshold,
    N,
    BLOCK_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load the full row once (float32).
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('inf')).to(tl.float32)

    # rank[i] = #{ j : x[j] < x[i] } + #{ j < i : x[j] == x[i] }, computed by
    # chunking the comparison so the on-chip broadcast stays BLOCK_SIZE x CHUNK.
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for c in tl.range(0, N, CHUNK):
        co = c + tl.arange(0, CHUNK)
        cmask = co < N
        xc = tl.load(x_ptr + row * N + co, mask=cmask, other=float('inf')).to(tl.float32)
        # (BLOCK_SIZE, CHUNK): 1 where chunk element < row element.
        lt = (xc[None, :] < x[:, None]).to(tl.int32)
        # (BLOCK_SIZE, CHUNK): 1 where chunk element == row element and at lower index.
        eq_before = ((xc[None, :] == x[:, None]) & (co[None, :] < offs[:, None])).to(tl.int32)
        rank += tl.sum(lt, 1) + tl.sum(eq_before, 1)

    # Reference: relu(argsort(x, dim=1) - threshold)  ->  relu(rank - threshold).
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
        CHUNK = 32
        _argsort_relu_kernel[(B,)](
            x, out,
            self.relu_threshold,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
            CHUNK=CHUNK,
        )
        return out
