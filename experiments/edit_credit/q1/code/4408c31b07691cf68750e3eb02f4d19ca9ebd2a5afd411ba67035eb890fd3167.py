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

    # torch.median along dim=1: even-length -> sorted[N//2 - 1],
    # odd-length -> sorted[N//2].
    s = tl.sort(x, dim=0)
    is_even = (N % 2) == 0
    idx = (N // 2 - 1) if is_even else (N // 2)
    med = tl.sum(tl.where(offs == idx, s, 0.0), axis=0)
    # tanh(med) = (1 - exp(-2*med)) / (1 + exp(-2*med))
    e = tl.exp(-2.0 * med)
    y = (1.0 - e) / (1.0 + e)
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
