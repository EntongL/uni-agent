import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel_v4(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)

    half = N // 2

    x_safe = tl.where(mask, x, 0.0)
    diff = x_safe[None, :] - x_safe[:, None]  # diff[j,i] = x[i] - x[j]
    both_valid = mask[None, :] & mask[:, None]
    less = (diff > 0) & both_valid  # less[j,i]=1 if x[j] < x[i]
    less_count = tl.sum(less.to(tl.int32), axis=0)  # # valid j with x[j] < x[i]

    # a[half-1]: element with less_count == half-1 -> max among less_count <= half-1
    a_lower = tl.max(tl.where((less_count <= half - 1) & mask, x_safe, float('-inf')), axis=0)
    result = tl.math.tanh(a_lower)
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
        _median_tanh_kernel_v4[(batch,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
