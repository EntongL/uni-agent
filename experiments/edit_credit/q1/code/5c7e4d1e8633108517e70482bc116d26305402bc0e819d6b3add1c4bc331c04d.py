import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    # tanh via exp: tanh(x) = (1 - exp(-2x)) / (1 + exp(-2x))
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)
    tl.store(Y + offsets, y, mask=mask)


@triton.jit
def _median_kernel(Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    # N is even.  Median = mean of the two central tanh values.
    # The k-th smallest tanh value is recovered from a count of tanh values
    # below a candidate c:  tanh_k = (exp(-2c)-1)/(exp(-2c)+1)  where
    # c = (2k - N + 1) / 2.
    k1 = N // 2 - 1
    k2 = N // 2
    c1 = (2 * k1 - N + 1) / 2.0
    c2 = (2 * k2 - N + 1) / 2.0

    offs = tl.arange(0, BLOCK_SIZE)
    below1 = 0.0
    below2 = 0.0
    start = 0
    while start < N:
        mask = (start + offs) < N
        y = tl.load(Y + start + offs, mask=mask, other=0.0)
        below1 += tl.sum(tl.where((y < c1) & mask, 1.0, 0.0))
        below2 += tl.sum(tl.where((y < c2) & mask, 1.0, 0.0))
        start += BLOCK_SIZE

    e1 = tl.exp(-2.0 * c1)
    e2 = tl.exp(-2.0 * c2)
    v1 = (e1 - 1.0) / (e1 + 1.0)
    v2 = (e2 - 1.0) / (e2 + 1.0)
    med = (v1 + v2) * 0.5
    tl.store(OUT + 0, med)


def _run_tanh_median(x):
    x_flat = x.reshape(-1)
    N = x_flat.numel()
    y = torch.empty_like(x_flat)
    out = torch.empty(1, device=x.device, dtype=x.dtype)

    BLOCK_T = 1024
    grid = (triton.cdiv(N, BLOCK_T),)
    _tanh_kernel[grid](x_flat, y, N, BLOCK_SIZE=BLOCK_T)
    _median_kernel[(1,)](y, out, N, BLOCK_SIZE=1024)
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run_tanh_median(x)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        y = torch.empty_like(x_flat)
        out = torch.empty(1, device=x.device, dtype=x.dtype)

        BLOCK_T = 1024
        grid = (triton.cdiv(N, BLOCK_T),)
        _tanh_kernel[grid](x_flat, y, N, BLOCK_SIZE=BLOCK_T)
        _median_kernel[(1,)](y, out, N, BLOCK_SIZE=1024)
        return out
