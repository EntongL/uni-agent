import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # For each element x[i], count how many elements are strictly smaller and
    # how many are equal, to identify the two middle order statistics of the
    # even-length row (N is even). Rank (0-based, stable) of x[i] is
    #   #j with x[j] < x[i]  +  #j with x[j] == x[i] and j < i
    # We want the elements whose rank is (N//2 - 1) and (N//2).
    le = tl.sum(tl.where((x[None, :] < x[:, None]) |
                         ((x[None, :] == x[:, None]) & (offs[None, :] <= offs[:, None])),
                         1, 0), 1)  # number of elements <= x[i] counting ties by index
    rank = le - 1  # 0-based rank
    half = N // 2
    lo_mask = rank == (half - 1)
    hi_mask = rank == half
    lo = tl.sum(tl.where(lo_mask, x, 0.0), 0)
    hi = tl.sum(tl.where(hi_mask, x, 0.0), 0)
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
