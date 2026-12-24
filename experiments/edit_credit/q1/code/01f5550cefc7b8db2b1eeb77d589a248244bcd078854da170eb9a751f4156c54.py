import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    vals = tl.load(base + offs, mask=mask, other=float('inf'))

    # Rank-counting (order statistics) median for even N.
    # For each element, count how many elements are smaller, and how many are
    # equal. For a target rank k, the k-th smallest value is the element with
    #   count_less < k  and  count_less + count_equal > k.
    # count_less[i] = sum_j (x_j < x_i) over valid j.
    le = (vals[:, None] < vals[None, :]).to(tl.int32)
    eq = (vals[:, None] == vals[None, :]).to(tl.int32)
    less = tl.sum(le, axis=1)
    equal = tl.sum(eq, axis=1)

    half = N // 2
    # lower = (N/2 - 1)-th smallest, upper = (N/2)-th smallest (0-indexed).
    lower = tl.sum(tl.where((less < (half - 1)) & ((less + equal) > (half - 1)), vals, 0.0), axis=0)
    upper = tl.sum(tl.where((less < half) & ((less + equal) > half), vals, 0.0), axis=0)
    med = (lower + upper) / 2.0

    # tanh(med) = 1 - 2 / (exp(2*med) + 1)
    e = tl.exp(2.0 * med)
    res = 1.0 - 2.0 / (e + 1.0)
    tl.store(out_ptr + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        B = x.shape[0]
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
