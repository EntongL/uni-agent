import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out, N, D3, BLOCK: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    x_ptrs = n * D3 + offs
    x = tl.load(x_ptrs)
    m = tl.max(x, axis=0)
    m = tl.log2(m)
    tl.store(Out + n, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, D1, D2, D3 = x.shape
        N = D0 * D2 * D3
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(D3)
        _maxlog2_kernel[(N,)](x, out, N, D3, BLOCK=BLOCK)
        return out
