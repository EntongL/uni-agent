import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('inf'))

    # Selection sort (ascending) over the row vector.
    for i in tl.static_range(BLOCK_SIZE):
        m = (offs == i)
        cur = tl.sum(tl.where(m, x, 0.0))
        greater = (x > cur) & (offs != i)
        tl.store(X + row * N + offs, tl.where(greater, cur, x), mask=mask)

    # Median for even N is the mean of the two middle elements.
    half = N // 2
    a = tl.sum(tl.where(offs == half - 1, x, 0.0))
    b = tl.sum(tl.where(offs == half, x, 0.0))
    med = (a + b) * 0.5
    val = tl.math.tanh(med)
    tl.store(OUT + row, val)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch, N = x.shape
        out = torch.empty(batch, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(batch,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
