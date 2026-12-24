import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X has shape (batch, N=128). For each row, compute median then tanh.
    # torch.median for even N=128: average of elements at sorted positions 63 and 64 (0-indexed).
    #
    # Approach: Use a "fencepost" / threshold method.
    # 1. Compute min and max of the row.
    # 2. Binary search for the threshold where exactly 64 elements are <= threshold.
    # 3. The two median values are the largest element <= threshold and the
    #    smallest element > threshold (when exactly 64 are <= threshold).
    #
    # But binary search on floats is imprecise. Let's use a different approach.
    #
    # Approach: "Select by counting"
    # For a candidate value v, count how many elements are < v and how many are == v.
    # The k-th smallest is the value v where count_less < k <= count_less + count_eq.
    #
    # For the median of 128 elements, we need the 64th and 65th smallest.
    #
    # Practical approach: Use the data values themselves as candidates.
    # For each element data[i], compute:
    #   less_i = count of data[j] < data[i]
    #   eq_i = count of data[j] == data[i]
    # The 64th smallest is data[i] where less_i < 64 <= less_i + eq_i
    # The 65th smallest is data[i] where less_i < 65 <= less_i + eq_i
    #
    # For unique values (random floats), eq_i = 1 for all i.
    # So 64th smallest: less_i = 63, i.e., 63 elements are less than it.
    # 65th smallest: less_i = 64.
    #
    # To compute less_i for all i, we need O(N^2) comparisons.
    # For N=128, that's 16384 comparisons. Let's do it in chunks.
    #
    # Chunked approach: split into 4 chunks of 32.
    # For each pair of chunks, compute cross-comparisons.
    # This uses 32x32 = 1024 elements per chunk pair, 16 pairs total.

    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    data = tl.load(X + row * BLOCK + cols)

    # Compute less_count for each element using chunked 2D comparisons
    # Split into 4 chunks of 32
    CHUNK = 32
    less_count = tl.zeros([BLOCK], dtype=data.dtype)

    for c in range(4):
        # Load chunk c
        chunk_cols = tl.arange(0, CHUNK)
        chunk = tl.load(X + row * BLOCK + c * CHUNK + chunk_cols)
        # Compare all data elements against this chunk
        # data[:, None] has shape [128, 1], chunk[None, :] has shape [1, 32]
        # Result: [128, 32] boolean
        cmp = (data[:, None] > chunk[None, :]).to(data.dtype)
        less_count += tl.sum(cmp, axis=1)

    # less_count[i] = number of elements strictly greater than data[i]
    # Wait, I have data > chunk, so this counts elements in chunk that are less than data[i].
    # Summing over all chunks: less_count[i] = number of all elements less than data[i].
    # For unique values: the k-th smallest has less_count = k.
    # 64th smallest (0-indexed 63): less_count = 63
    # 65th smallest (0-indexed 64): less_count = 64

    # Find the elements with less_count 63 and 64
    val63 = tl.sum(tl.where(less_count == 63, data, 0.0))
    val64 = tl.sum(tl.where(less_count == 64, data, 0.0))

    median_val = (val63 + val64) / 2.0
    result = tl.math.tanh(median_val)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n = x.shape[1]
        _median_tanh_kernel[(x.shape[0],)](x, out, n, BLOCK=n)
        return out
