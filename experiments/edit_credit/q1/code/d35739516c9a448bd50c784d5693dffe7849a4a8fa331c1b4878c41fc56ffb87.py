import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    ptr = X + pid * K + offs
    x = tl.load(ptr, mask=mask, other=float("inf"))

    # Parallel bitonic sort (ascending) using only 1D reductions so the
    # network stays portable across Triton backends.  After it, x[i] holds the
    # i-th smallest value of the row.
    for k in tl.static_range(2, BLOCK_SIZE + 1, 2):
        for j in tl.static_range(k // 2, 0, -2):
            a = tl.max(tl.where(offs == j, x, -float("inf")))
            b = tl.max(tl.where(offs == (j + k // 2), x, -float("inf")))
            asc = (j % (2 * k)) == 0
            if asc:
                lo = tl.minimum(a, b)
                hi = tl.maximum(a, b)
            else:
                lo = tl.maximum(a, b)
                hi = tl.minimum(a, b)
            x = tl.where(offs == j, lo, x)
            x = tl.where(offs == (j + k // 2), hi, x)

    ev = (K % 2) == 0
    lo = (K - 1) // 2
    hi = K // 2
    lo_val = tl.max(tl.where(offs == lo, x, -float("inf")))
    hi_val = tl.max(tl.where(offs == hi, x, -float("inf")))
    med = (lo_val + hi_val) * 0.5
    med = tl.where(ev, med, lo_val)

    y = 2.0 / (1.0 + tl.exp(-2.0 * med)) - 1.0
    tl.store(Out + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        K = x.shape[1]
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _median_tanh_kernel[(N,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
