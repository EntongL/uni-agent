import torch
import triton
import triton.language as tl


@triton.jit
def _dist_kernel(X, Y, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    # Frobenius/L2 distance between x and y: d = sqrt(sum((x - y)^2)).
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_elem, BLOCK_SIZE):
        idx = start + offs
        m = idx < n_elem
        x = tl.load(X + idx, mask=m, other=0.0).to(tl.float32)
        y = tl.load(Y + idx, mask=m, other=0.0).to(tl.float32)
        d = x - y
        acc += d * d
    s = tl.sum(acc, 0)
    tl.store(Out, s)


@triton.jit
def _sinc_kernel(D, Out, BLOCK_SIZE: tl.constexpr):
    # sinc(d) = sin(pi*d)/(pi*d) = e^{-t}(s(t) + c(t)*e^{-t}),  t = pi*d.
    # sin/cos computed from argument-reduced Taylor series; trig argument
    # reduction done with floor/exp2 so no device-specific tl.sin/tl.cos is needed.
    LOG2_PI = 1.6514961294727792656324325655733897
    ONE_OVER_LOG2_PI = 0.60418916886422032820727577877458586

    C0 = 1.0
    C1 = -1.6666667163372039795e-01
    C2 = 8.3333333333274650944e-03
    C3 = -1.9841269841185205366e-04
    C4 = 2.7557319223985890758e-06
    D0 = 0.0
    D1 = -0.5
    D2 = 4.1666666666666665463e-02
    D3 = -1.3888888888888888398e-03
    D4 = 2.4801587301587301587e-05
    D5 = -2.7557319223985890758e-07

    offs = tl.arange(0, BLOCK_SIZE)
    m = offs == 0
    d = tl.load(D + offs, mask=m, other=0.0)

    t = d * ONE_OVER_LOG2_PI
    k = tl.floor(t)
    x = t - k

    q1 = x * x
    q2 = q1 * x
    s = (((((C4 * q2 + C3) * x + C2) * x + C1) * x + C0) * x)
    c = (((((D5 * q2 + D4) * x + D3) * x + D2) * x + D1) * q1 + D0)

    kk = tl.cast(k, tl.int32)
    odd = (kk & 1) != 0
    s = tl.where(odd, -s, s)
    c = tl.where(odd, -c, c)

    pi_d = d * LOG2_PI
    e = tl.exp2(-pi_d)
    sinc = e * (s + c * e)
    sinc = tl.where(d == 0.0, 1.0, sinc)
    tl.store(Out + offs, sinc, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        device = x.device
        flat_x = x.reshape(-1)
        flat_y = y.reshape(-1)
        n = flat_x.numel()

        dist = torch.zeros((), dtype=torch.float32, device=device)
        out = torch.zeros((1,), dtype=x.dtype, device=device)

        BLOCK = 1024
        _dist_kernel[(1,)](flat_x, flat_y, dist, n, BLOCK_SIZE=BLOCK)
        _sinc_kernel[(1,)](dist, out, BLOCK_SIZE=4)
        return out
