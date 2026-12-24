import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # Each program handles one row of the input
    row = tl.program_id(0)
    # Load the entire row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)

    # Argsort: for each position, count how many elements are smaller,
    # or handle ties by index. We do a stable argsort.
    # For each output position j, find the index of the j-th smallest element.
    # Approach: for each element i, compute its rank = number of elements
    # strictly less than vals[i] + number of elements equal to vals[i] with index < i
    result = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for i in range(N):
        vi = tl.load(x_ptr + row * N + i)
        # count elements strictly less than vi
        less = tl.sum(tl.where((vals < vi) & (cols < N), 1, 0).to(tl.int32))
        # count elements equal to vi with index < i (for stability)
        equal_before = tl.sum(tl.where((vals == vi) & (cols < i) & (cols < N), 1, 0).to(tl.int32))
        rank = less + equal_before
        # Place index i at position rank
        result = tl.where(cols == rank, i, result)

    # Apply sin and store
    sin_vals = tl.sin(result.to(tl.float32))
    tl.store(out_ptr + row * N + cols, sin_vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.input_size]
        _argsort_sin_kernel[(x.shape[0],)](x, out, N, BLOCK_N=128)
        return out
