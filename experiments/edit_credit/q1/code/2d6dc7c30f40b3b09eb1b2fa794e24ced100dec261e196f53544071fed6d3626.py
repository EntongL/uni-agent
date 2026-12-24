import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, N, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N

    # Load the full row into registers
    vals = tl.load(x_ptr + base + tl.arange(0, BLOCK))

    # Selection sort: for each output position j, find the j-th smallest element's index
    # We track which elements have been "used" by setting them to infinity
    # For N=512, this is O(N^2) but with small constant
    # We process in chunks to avoid large intermediate tensors

    # Use a loop-based selection approach
    # For each position j, find argmin of remaining elements
    # Track used elements with a mask

    # Since we can't easily do iterative argmin in Triton without loops over scalars,
    # let's use a different approach: bucket/radix sort on the indices

    # Actually, let's use a simpler approach:
    # The output is argsort(x, dim=1), which gives indices that would sort x.
    # Then we apply relu(index - threshold).
    # So out[j] = relu(argsort_result[j] - threshold)
    # where argsort_result[j] is the index of the j-th smallest element.

    # For N=512, let's use a bitonic sort or insertion sort approach.
    # Actually, the simplest correct approach: for each output position j,
    # the value is the index of the j-th smallest element.
    # We can compute this by: for each element i, its rank = number of elements smaller than it
    # (with tie-breaking by index for stability).

    # The problem was the 512x512 comparison matrix. Let's split it into chunks.
    # Process in chunks of 64: for each chunk of i's, compare against all k's in chunks of 64.

    # Actually, let me try a different decomposition:
    # rank[i] = sum over k of (vals[k] < vals[i] or (vals[k] == vals[i] and k < i))
    # We can compute this by iterating over k in chunks.

    # Let's use a loop over chunks of k
    # For each chunk of 64 k-values, compute contributions to all 512 i-values
    # That's 512 x 64 = 32768 comparisons per chunk, 8 chunks total

    CHUNK: tl.constexpr = 64
    ranks = tl.zeros([BLOCK], dtype=tl.int32)

    for k_start in range(0, BLOCK, CHUNK):
        k_idx = k_start + tl.arange(0, CHUNK)
        vk = tl.load(x_ptr + base + k_idx)  # (CHUNK,)
        # For each i (BLOCK,), count how many k in this chunk satisfy the condition
        # vi is (BLOCK, 1), vk is (1, CHUNK)
        vi = vals[:, None]  # (BLOCK, 1)
        vk_row = vk[None, :]  # (1, CHUNK)
        idx_i = tl.arange(0, BLOCK)[:, None]  # (BLOCK, 1)
        idx_k = k_idx[None, :]  # (1, CHUNK)

        less = (vk_row < vi).to(tl.int32)  # (BLOCK, CHUNK)
        equal_less = ((vk_row == vi) & (idx_k < idx_i)).to(tl.int32)  # (BLOCK, CHUNK)
        ranks += tl.sum(less + equal_less, axis=1)  # (BLOCK,)

    # Now ranks[i] gives the sorted position of element i
    # out[ranks[i]] = i (the original index)
    # Apply relu: out[ranks[i]] = max(i - threshold, 0)
    indices = tl.arange(0, BLOCK)
    result = tl.maximum(indices.to(tl.float32) - threshold, 0.0)
    tl.store(out_ptr + base + ranks, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.relu_threshold = relu_threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[1]
        _argsort_relu_kernel[(x.shape[0],)](
            x, out, N, self.relu_threshold,
            BLOCK=N,
        )
        return out
