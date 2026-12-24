import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    diff = x - y
    ss = tl.sum(diff * diff)
    d = tl.sqrt(ss)
    pi = 3.14159265358979323846
    pi_d = pi * d
    # sinc(d) = sin(pi*d)/(pi*d); at d=0 it is 1 (limit).
    s = tl.sin(pi_d) / pi_d
    tl.store(Out, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        N = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(N)
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
