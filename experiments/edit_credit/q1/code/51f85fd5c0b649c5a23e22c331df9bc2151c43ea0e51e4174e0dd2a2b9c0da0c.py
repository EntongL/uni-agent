import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    # if m is +inf: m - m = nan -> exp = nan -> sum = nan -> log = nan -> isinf False
    # if m is -inf: m - m = nan -> same -> False
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    val = m + tl.log(s)
    isinf = tl.isinf(val)
    tl.store(OUT + row, isinf)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsumexp_isinf_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
