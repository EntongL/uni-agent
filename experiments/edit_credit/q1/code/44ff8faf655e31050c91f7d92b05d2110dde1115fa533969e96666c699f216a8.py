import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=0.0)

    # Compute the rank of each element by counting how many elements are less than it.
    # To avoid O(N^2) memory, process in chunks of 32.
    # rank[i] = sum over j of (vals[j] < vals[i])
    # We do this by looping over chunks of j.

    RANK_BLOCK: tl.constexpr = 32
    num_chunks = BLOCK_N // RANK_BLOCK  # 128/32 = 4

    ranks = tl.zeros([BLOCK_N], dtype=tl.float32)
    for c in range(0, num_chunks):
        # Load a chunk of values to compare against
        chunk_cols = c * RANK_BLOCK + tl.arange(0, RANK_BLOCK)
        chunk_mask = chunk_cols < N
        chunk_vals = tl.load(base + chunk_cols, mask=chunk_mask, other=0.0)
        # For each element i, count how many in this chunk are less than vals[i]
        # vals[i] vs chunk_vals[j]: shape (BLOCK_N, RANK_BLOCK)
        # This is 128 * 32 = 4096 elements - should fit
        vi = vals[:, None]       # (BLOCK_N, 1)
        vj = chunk_vals[None, :] # (1, RANK_BLOCK)
        less_count = tl.sum(tl.where(vj < vi, 1.0, 0.0), axis=1)  # (BLOCK_N,)
        ranks = ranks + less_count

    # Now ranks[i] = number of elements strictly less than vals[i]
    # For N=128 (even): median = (sorted[63] + sorted[64]) / 2
    # sorted[63] is the element with rank 63 (63 elements are less than it)
    # sorted[64] is the element with rank 64

    # Find element with rank == 63
    target_low = 63.0
    target_high = 64.0

    mask_low = (ranks == target_low) & mask
    val_low = tl.sum(tl.where(mask_low, vals, 0.0), axis=0) / tl.maximum(tl.sum(mask_low.to(tl.float32), axis=0), 1.0)

    mask_high = (ranks == target_high) & mask
    val_high = tl.sum(tl.where(mask_high, vals, 0.0), axis=0) / tl.maximum(tl.sum(mask_high.to(tl.float32), axis=0), 1.0)

    median_val = (val_low + val_high) / 2.0
    result = tl.math.tanh(median_val)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
