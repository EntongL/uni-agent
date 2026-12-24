import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + base + offs, mask=mask, other=float("inf"))
    sorted_vals = tl.sort(vals, 0)
    lo = tl.sum((offs < N // 2).to(tl.int32), 0)
    idx_lo = lo - 1
    idx_hi = N - lo - 1
    val_lo = tl.sum(tl.where(offs == idx_lo, sorted_vals, 0.0), 0)
    val_hi = tl.sum(tl.where(offs == idx_hi, sorted_vals, 0.0), 0)
    med = (val_lo + val_hi) * 0.5
    e = tl.exp(2.0 * med)
    y = (e - 1.0) / (e + 1.0)
    tl.store(Out + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch, n = x.shape
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _median_tanh_kernel[(batch,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
