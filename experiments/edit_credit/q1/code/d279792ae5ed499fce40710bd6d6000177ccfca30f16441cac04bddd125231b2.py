import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, OUT, N, k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=float("-inf"))
    nan_mask = tl.math.isnan(vals)
    vals = tl.where(nan_mask, float("-inf"), vals)
    kth = tl.topk(vals, k)[1]
    keep = vals >= kth
    keep = keep & (offs < N) & (~nan_mask)
    s = tl.sum(tl.where(keep, vals, 0.0))
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(x.shape[0], -1)
        B, N = x2.shape
        out = torch.empty((B,), dtype=x2.dtype, device=x2.device)
        BLOCK = triton.next_power_of_2(N)
        _topk_nansum_kernel[(B,)](x2, out, N, self.k, BLOCK=BLOCK)
        return out
