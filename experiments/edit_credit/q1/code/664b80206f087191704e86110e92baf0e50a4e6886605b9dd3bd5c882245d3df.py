import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(x_ptr, out_ptr, N, threshold, BLOCK: tl.constexpr, ICHUNK: tl.constexpr, KCHUNK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N

    # We need to compute ranks for all N elements.
    # rank[i] = number of k such that vals[k] < vals[i] or (vals[k] == vals[i] and k < i)
    # Then out[rank[i]] = relu(i - threshold)
    #
    # To avoid large intermediates, we process i in chunks of ICHUNK
    # and k in chunks of KCHUNK.
    # For each (i_chunk, k_chunk) pair, we compute ICHUNK x KCHUNK comparisons.

    # First, we need to store ranks somewhere. Since we can't use shared memory
    # explicitly in Triton, we'll compute ranks for one i-chunk at a time and
    # store the results directly.

    # For each i-chunk:
    for i_start in range(0, BLOCK, ICHUNK):
        i_idx = i_start + tl.arange(0, ICHUNK)
        vi = tl.load(x_ptr + base + i_idx)  # (ICHUNK,)

        # Compute rank for each i in this chunk
        # rank = sum over all k of (vals[k] < vi or (vals[k] == vi and k < i))
        ranks = tl.zeros([ICHUNK], dtype=tl.int32)

        for k_start in range(0, BLOCK, KCHUNK):
            k_idx = k_start + tl.arange(0, KCHUNK)
            vk = tl.load(x_ptr + base + k_idx)  # (KCHUNK,)

            # Compare: vi is (ICHUNK, 1), vk is (1, KCHUNK)
            vi_col = vi[:, None]  # (ICHUNK, 1)
            vk_row = vk[None, :]  # (1, KCHUNK)
            i_col = i_idx[:, None]  # (ICHUNK, 1)
            k_row = k_idx[None, :]  # (1, KCHUNK)

            less = (vk_row < vi_col).to(tl.int32)  # (ICHUNK, KCHUNK)
            equal_less = ((vk_row == vi_col) & (k_row < i_col)).to(tl.int32)  # (ICHUNK, KCHUNK)
            ranks += tl.sum(less + equal_less, axis=1)  # (ICHUNK,)

        # Store results: out[base + ranks[j]] = relu(i_idx[j] - threshold)
        result = tl.maximum(i_idx.to(tl.float32) - threshold, 0.0)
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
            BLOCK=N, ICHUNK=32, KCHUNK=32,
        )
        return out
