import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    # Load the row padded with +inf.  +inf sorts to the top, so the padded
    # lanes can never fall into the median window and never affect the result.
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # Ascending sort of the whole (padded) row.  N is a power of two here
    # (128), so BLOCK == N and every lane holds a real value.
    s = tl.sort(x)

    # Median indices (0-based): even N -> (N//2 - 1, N//2); odd N -> both (N-1)//2.
    lo_k = (N - 1) // 2
    hi_k = N // 2
    # Gather the two center lanes via a masked reduction (no tensor indexing).
    lo = tl.sum(tl.where(offs == lo_k, s, 0.0))
    hi = tl.sum(tl.where(offs == hi_k, s, 0.0))
    med = (lo + hi) * 0.5
    y = tl.math.tanh(med)
    tl.store(Out + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N=N, BLOCK=BLOCK)
        return out
