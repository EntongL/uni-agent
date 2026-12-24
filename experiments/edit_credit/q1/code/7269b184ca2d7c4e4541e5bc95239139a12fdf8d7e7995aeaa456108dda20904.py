import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    x = tl.where(mask, x, float('-inf'))

    half = N // 2

    # less_count[i] = number of valid elements strictly less than x[i]
    # Only compare among valid elements
    x_col = tl.where(mask[:, None], x[:, None], float('-inf'))
    x_row = tl.where(mask[None, :], x[None, :], float('inf'))
    less = (x_col < x_row) & mask[None, :]
    less_count = tl.sum(less.to(tl.int32), axis=0)

    # a[half-1] = max { x_i : less_count_i < half }  (among valid)
    # a[half]   = min { x_i : less_count_i >= half } (among valid)
    a_lower = tl.max(tl.where((less_count < half) & mask, x, float('-inf')), axis=0)
    a_upper = tl.min(tl.where((less_count >= half) & mask, x, float('inf')), axis=0)
    median = (a_lower + a_upper) / 2
    result = tl.math.tanh(median)
    tl.store(Out + row, result)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        n = x.shape[1]
        out = torch.empty(batch, device=x.device, dtype=x.dtype)
        BLOCK_N = _next_pow2(n)
        _median_tanh_kernel[(batch,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
