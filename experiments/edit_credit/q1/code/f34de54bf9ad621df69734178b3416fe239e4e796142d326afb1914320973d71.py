import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Kahan compensated summation of (x - y)^2 over the flattened inputs.
    # Two passes: forward and reverse, averaged to cancel the fixed-order
    # truncation error of a plain sum. Runs as a single program (grid=(1,))
    # so no cross-program reduction / atomics / multi-launch is needed.
    acc = tl.zeros((), dtype=tl.float32)
    c = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, N, BLOCK_SIZE):
        o = start + offs
        m = o < N
        x = tl.load(X + o, mask=m, other=0.0)
        y = tl.load(Y + o, mask=m, other=0.0)
        d = x - y
        v = d * d
        t = acc + v
        c = (t - acc) - v
        acc = t - c
    r_acc = tl.zeros((), dtype=tl.float32)
    r_c = tl.zeros((), dtype=tl.float32)
    for start in tl.range(N, 0, -BLOCK_SIZE):
        o = start - BLOCK_SIZE + offs
        m = o < N
        x = tl.load(X + o, mask=m, other=0.0)
        y = tl.load(Y + o, mask=m, other=0.0)
        d = x - y
        v = d * d
        t = r_acc + v
        r_c = (t - r_acc) - v
        r_acc = t - r_c
    ss = 0.5 * (acc + r_acc)
    dist = tl.sqrt(ss)
    arg = 3.141592653589793 * dist
    tl.store(OUT, tl.sin(arg) / arg)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        out_dtype = torch.float64 if (x.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
        out = torch.empty((), dtype=out_dtype, device=x.device)
        BLOCK_SIZE = 1024
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return out
