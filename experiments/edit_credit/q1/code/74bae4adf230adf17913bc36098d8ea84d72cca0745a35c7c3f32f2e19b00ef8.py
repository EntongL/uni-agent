import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    vals = tl.load(base + tl.arange(0, BLOCK))

    # Compute less_counts and eq_counts using chunked comparisons to avoid UB overflow.
    # less_counts[i] = number of elements strictly less than vals[i]
    # eq_counts[i] = number of elements equal to vals[i]
    # We compute these by comparing vals[:, None] against vals in chunks.

    less_counts = tl.zeros([BLOCK], dtype=tl.int32)
    eq_counts = tl.zeros([BLOCK], dtype=tl.int32)

    for c in range(0, BLOCK, CHUNK):
        chunk = tl.load(base + c + tl.arange(0, CHUNK))
        # Compare each vals[i] against each chunk[j]
        # less: chunk[j] < vals[i]  =>  (chunk[None, :] < vals[:, None])
        less_chunk = (chunk[None, :] < vals[:, None]).to(tl.int32)
        eq_chunk = (chunk[None, :] == vals[:, None]).to(tl.int32)
        less_counts += tl.sum(less_chunk, axis=1)
        eq_counts += tl.sum(eq_chunk, axis=1)

    # For N=128 (even): lower median at position 63, upper at position 64
    lower_target = N // 2 - 1  # 63
    upper_target = N // 2      # 64

    lower_mask = (less_counts <= lower_target) & (lower_target < less_counts + eq_counts)
    upper_mask = (less_counts <= upper_target) & (upper_target < less_counts + eq_counts)

    lower_median = tl.sum(tl.where(lower_mask, vals, 0.0))
    upper_median = tl.sum(tl.where(upper_mask, vals, 0.0))

    median = (lower_median + upper_median) * 0.5
    result = tl.math.tanh(median)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        _median_tanh_kernel[(x.shape[0],)](x, out, N, BLOCK=N, CHUNK=32)
        return out
