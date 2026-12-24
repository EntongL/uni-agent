import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # Load the full row
    vals = tl.load(base + tl.arange(0, BLOCK))
    # Median: sort and take middle. Use a selection approach.
    # For even N, median = average of two middle elements.
    # We compute median via sorting using a simple approach:
    # count how many elements are less than each candidate.
    # Simpler: use tl.sort if available, else manual.
    # Use the approach: median = element at index N//2 - 1 and N//2 for even,
    # or N//2 for odd. We'll use a selection method.
    # For small N (128), we can do a full sort via repeated min extraction,
    # but that's O(N^2). Instead, use the definition:
    # median = (1/N) * sum of |x - c| minimized... too complex.
    # Practical approach for fixed small N: use tl.sort
    sorted_vals = tl.sort(vals)
    mid = N // 2
    if N % 2 == 0:
        median = (sorted_vals[mid - 1] + sorted_vals[mid]) * 0.5
    else:
        median = sorted_vals[mid]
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
        _median_tanh_kernel[(x.shape[0],)](x, out, N, BLOCK=N)
        return out
