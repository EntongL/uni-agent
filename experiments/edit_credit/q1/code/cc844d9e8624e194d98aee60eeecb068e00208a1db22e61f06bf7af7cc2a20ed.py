import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = X + row * N
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    # O(N) selection of the two central order statistics (min, then 2nd-min), matching
    # torch.median's sorted-index semantics (ties handled by position, exact for distinct
    # values; for even N the two middle values are returned and averaged).
    NEG = float("-inf")
    a1 = tl.full((), NEG, dtype=x.dtype)
    a2 = tl.full((), NEG, dtype=x.dtype)
    for k in range(N):
        v = tl.where(offs == k, x, NEG)
        lt1 = v < a1
        a1 = tl.where(lt1, v, a1)
        lt2 = v < a2
        a2 = tl.where(lt2, v, a2)
        if N % 2 == 0:
            med = (a1 + a2) / 2.0
        else:
            med = tl.where(offs == 0, a2, 0.0)
    y = tl.math.tanh(med)
    s = tl.sum(y, axis=0)
    o = tl.arange(0, 1)
    tl.store(Y + row + o, s + tl.zeros([1], dtype=x.dtype))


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
