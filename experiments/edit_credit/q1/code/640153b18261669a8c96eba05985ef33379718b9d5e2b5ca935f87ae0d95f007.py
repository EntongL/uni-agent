import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    cols = tl.arange(0, BLOCK_N)
    mask = cols < in_features
    vals = tl.load(base + cols, mask=mask, other=float('inf'))

    # For even N, median = (N/2-th smallest + (N/2+1)-th smallest) / 2
    # Using 1-indexed: median = (a[N/2] + a[N/2+1]) / 2
    # For N=128: median = (a[64] + a[65]) / 2
    #
    # Approach: for each element vals[i], compute its 0-indexed ascending rank
    # rank[i] = number of elements strictly less than vals[i]
    # For distinct values, the element with rank == 63 is the 64th smallest (a[64] 1-indexed)
    # and the element with rank == 64 is the 65th smallest (a[65] 1-indexed)

    # Compute rank: for each i, count how many j have vals[j] < vals[i]
    # vals_expanded: [BLOCK_N, 1] and [1, BLOCK_N] for broadcasting
    vals_col = vals[:, None]  # [BLOCK_N, 1]
    vals_row = vals[None, :]  # [1, BLOCK_N]
    # less_mask[i,j] = 1 if vals[j] < vals[i]
    less_mask = (vals_row < vals_col).to(tl.int32)
    # rank[i] = sum over j of less_mask[i,j] = number of elements less than vals[i]
    rank = tl.sum(less_mask, axis=1)  # [BLOCK_N]

    n = in_features  # 128
    half = n // 2  # 64
    # We want elements with rank == half-1 (63) and rank == half (64)
    # For distinct values, exactly one element has each rank
    lower_mid = tl.where(rank == half - 1, vals, float('-inf'))
    upper_mid = tl.where(rank == half, vals, float('-inf'))
    lower_val = tl.max(lower_mid)
    upper_val = tl.max(upper_mid)
    median = (lower_val + upper_val) / 2.0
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
        grid = (x.shape[0],)
        _median_tanh_kernel[grid](x, out, self.in_features, BLOCK_N=128)
        return out
