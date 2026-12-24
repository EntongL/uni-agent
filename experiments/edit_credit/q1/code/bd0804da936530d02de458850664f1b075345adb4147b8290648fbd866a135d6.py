import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('inf'))

    # Stable (index-aware) sort so the even-length median matches
    # torch.median: lower = x[N//2 - 1], upper = x[N//2].
    order = tl.argsort(x, dim=0)
    vals = tl.gather(x, order, axis=0)
    lower = tl.sum(tl.where(order == (N // 2 - 1), vals, 0.0), axis=0)
    upper = tl.sum(tl.where(order == (N // 2), vals, 0.0), axis=0)
    med = (lower + upper) * 0.5
    y = tl.tanh(med)
    tl.store(OUT + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
