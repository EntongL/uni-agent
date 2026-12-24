import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    d = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < N
    a = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
    diff = a - b
    d = tl.sum(diff * diff)
    dist = tl.sqrt(d)
    res = tl.where(dist == 0.0, 1.0, tl.sin(tl.pi * dist) / (tl.pi * dist))
    tl.store(Out, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
