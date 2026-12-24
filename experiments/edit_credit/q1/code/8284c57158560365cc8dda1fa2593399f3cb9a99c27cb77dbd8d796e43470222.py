import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, N, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    # Load the full row
    vals = tl.load(x_ptr + base + tl.arange(0, BLOCK))
    # argsort: for each output position j, find the index of the j-th smallest element
    # We compute ranks via counting: rank[i] = number of elements < vals[i]
    # For ties, use stable ordering by index
    # Approach: for each position j in output, the value is the j-th smallest
    # Use a simple selection: for j in 0..N-1, find min of remaining
    # This is O(N^2) but N=512 is small
    # Better: compute sort indices using a comparison matrix
    # For N=512, we can do: sorted_idx[j] = argmin of remaining elements
    # Let's use the ranking approach:
    # rank[i] = sum over k of (vals[k] < vals[i]) + (vals[k] == vals[i] and k < i)
    # This gives a stable rank for each element
    # Then out[rank[i]] = i (the index), and we apply relu to the index value

    # Compute ranks: for each element i, count how many elements are smaller,
    # or equal but with smaller index
    # vals shape: (BLOCK,)
    # Compare all pairs: (BLOCK, BLOCK)
    # less[i,k] = vals[k] < vals[i]
    # equal[i,k] = vals[k] == vals[i] and k < i
    # rank[i] = sum_k (less[i,k] + equal[i,k])

    # vals[:, None] is (BLOCK, 1), vals[None, :] is (1, BLOCK)
    vi = vals[:, None]  # (BLOCK, 1) - element i
    vk = vals[None, :]  # (1, BLOCK) - element k
    idx_i = tl.arange(0, BLOCK)[:, None]  # (BLOCK, 1)
    idx_k = tl.arange(0, BLOCK)[None, :]  # (1, BLOCK)

    less = (vk < vi).to(tl.int32)  # vals[k] < vals[i]
    equal_less_idx = ((vk == vi) & (idx_k < idx_i)).to(tl.int32)  # vals[k] == vals[i] and k < i
    ranks = tl.sum(less + equal_less_idx, axis=1)  # (BLOCK,)

    # Now out[ranks[i]] = i (the original index), then apply relu(index - threshold)
    # We need to scatter: for each i, out[ranks[i]] = i
    # Use tl.store with computed indices
    # out_ptr + row * N + ranks = vals_index (which is just arange)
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
