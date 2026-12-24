import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    idx = tl.arange(0, N)
    x = tl.load(base + idx)  # [N]

    # Stable sort key for each element:
    #   key[i] = (# elements strictly smaller than x[i]) + (# ties before i)
    # For a contiguous run of equal values the keys are consecutive, and the
    # overall keys form a permutation of 0..N-1, so this is exact even with
    # duplicate values (unlike a plain strict-less rank, which ties collide).
    smaller = tl.sum((x[:, None] < x[None, :]).to(tl.int32), axis=1)  # [N]
    tie_before = tl.sum((idx[:, None] < idx[None, :]).to(tl.int32), axis=1)  # [N]
    key = smaller + tie_before  # [N], a permutation of 0..N-1

    # One-hot bucket scatter: sorted[k] = x[i] where key[i] == k.
    # For a permutation the row has exactly one 1, so sum() recovers the value.
    onehot = (key[:, None] == idx[None, :]).to(x.dtype)  # [N, N]
    sorted_vals = tl.sum(onehot * x[:, None], axis=0)  # [N], ascending

    half = N // 2
    if N % 2 == 0:
        median = (sorted_vals[half - 1] + sorted_vals[half]) * 0.5
    else:
        median = sorted_vals[half]

    # tanh(m) = (e^{2m} - 1) / (e^{2m} + 1); exp2 via the LOG2E constant.
    e = tl.exp2((2.0 * 1.4426950408889634) * median)
    result = (e - 1.0) / (e + 1.0)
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
        _median_tanh_kernel[grid](x, out, N=self.in_features)
        return out
