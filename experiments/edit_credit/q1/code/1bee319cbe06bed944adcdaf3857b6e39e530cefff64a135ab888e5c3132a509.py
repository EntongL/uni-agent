import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    # One program per row. Compute the per-row median exactly via selection rank
    # (histogram of pairwise comparisons) instead of a full in-register sort, which is
    # both too heavy and numerically fragile. The whole computation is carried out in
    # fp32 so it matches the reference (torch.median + torch.tanh in fp32); on the NPU
    # backend the tensor dtype defaults to fp16, so we upcast on load and cast the
    # result back down on store.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = X + row * N
    xf = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    # Only the first N lanes are real; padded lanes must not contribute to sums.
    xf = tl.where(mask, xf, 0.0)

    # C[i, j] = 1 when xf[i] > xf[j]. A lane i strictly greater than exactly (N - k)
    # lanes sits at rank (N - k - 1) in ascending order.
    gt = tl.where(xf[:, None] > xf[None, :], 1, 0)
    less_count = tl.sum(gt, axis=1)

    if N % 2 == 0:
        # Median = mean of order statistics at 0-based positions (N/2 - 1) and (N/2).
        k = N // 2
        w = tl.where(less_count == N - k, 1, 0) + tl.where(less_count == N - k + 1, 1, 0)
        med = tl.sum(xf * w, axis=0) / 2.0
    else:
        # Odd length: median is the single order statistic at position N // 2.
        k = N // 2
        w = tl.where(less_count == N - k - 1, 1, 0)
        med = tl.sum(xf * w, axis=0)

    y = tl.math.tanh(med)
    one = tl.arange(0, 1)
    tl.store(Y + row + one, (y + tl.zeros([1], dtype=tl.float32)).to(Y.dtype.element_ty))


def _next_pow2(n):
    return max(2, triton.next_power_of_2(n))


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_N = _next_pow2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
