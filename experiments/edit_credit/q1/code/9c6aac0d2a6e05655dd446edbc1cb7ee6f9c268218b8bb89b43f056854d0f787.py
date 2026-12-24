import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('inf'))
    keep = mask

    half = N // 2
    lo = float('inf')
    hi = float('inf')
    # Iteration i removes the current minimum of the still-available elements,
    # which is the i-th (0-based) smallest value.  Capture the (half-1)-th and
    # half-th values; their mean is the even-length median.
    for i in range(half + 1):
        cur = tl.where(keep, x, float('inf'))
        val = tl.min(cur, 0)
        keep = keep & (x > val)
        if i == half - 1:
            lo = val
        if i == half:
            hi = val
    med = (lo + hi) * 0.5
    e = tl.exp(2.0 * med)
    res = (e - 1.0) / (e + 1.0)
    tl.store(Y + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch, N = x.shape
        y = torch.empty((batch,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(batch,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
