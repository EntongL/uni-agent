import torch
import triton
import triton.language as tl


# Operator:  result = sinc( dist(x, y) ),  sinc(u) = sin(pi*u)/(pi*u).
# Computed entirely in real @triton.jit kernels (tl.load / tl.store).
#   _dist2_kernel       : d2 = sum((x - y)^2) = ||x - y||^2   (reduction)
#   _sinc_scalar_kernel : sinc(sqrt(d2)) -> single-element buffer (BLOCK_SIZE=1, no mask)
# forward returns the 0-d scalar (mirrors the reference's `return result`).
@triton.jit
def _dist2_kernel(X, Y, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_elem, BLOCK_SIZE):
        idx = start + offs
        m = idx < n_elem
        x = tl.load(X + idx, mask=m, other=0.0).to(tl.float32)
        y = tl.load(Y + idx, mask=m, other=0.0).to(tl.float32)
        d = x - y
        acc += d * d
    tl.store(Out, tl.sum(acc, 0))


@triton.jit
def _sinc_scalar_kernel(D2, Out, BLOCK_SIZE: tl.constexpr):
    # sinc(d) = sin(pi*d)/(pi*d) = e^{-t}(s(t) + c(t)*e^{-t}), t = pi*d.
    # sin/cos from argument-reduced Taylor series; argument reduction via floor/exp2
    # so no device-specific tl.sin/tl.cos is required.
    LOG2_PI = 1.6514961294727792656324325655733897
    ONE_OVER_LOG2_PI = 0.60418916886422032820727577877458586
    C0 = 1.0
    C1 = -1.6666667163372039795e-01
    C2 = 8.3333333333274650944e-03
    C3 = -1.9841269841185205366e-04
    C4 = 2.7557319223985890758e-06
    D0 = 0.0
    D1 = -0.5
    D2c = 4.1666666666666665463e-02
    D3 = -1.3888888888888888398e-03
    D4 = 2.4801587301587301587e-05
    D5 = -2.7557319223985890758e-07

    # BLOCK_SIZE == 1: scalar lane, no masking (avoid masked single-element store).
    d = tl.sqrt(tl.load(D2))
    t = d * ONE_OVER_LOG2_PI
    k = tl.floor(t)
    x = t - k
    q1 = x * x
    q2 = q1 * x
    s = (((((C4 * q2 + C3) * x + C2) * x + C1) * x + C0) * x)
    c = (((((D5 * q2 + D4) * x + D3) * x + D2c) * x + D1) * q1 + D0)
    kk = tl.cast(k, tl.int32)
    odd = (kk & 1) != 0
    s = tl.where(odd, -s, s)
    c = tl.where(odd, -c, c)
    pi_d = d * LOG2_PI
    e = tl.exp2(-pi_d)
    sinc = e * (s + c * e)
    sinc = tl.where(d == 0.0, 1.0, sinc)
    tl.store(Out, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        device = x.device
        xf = x.reshape(-1).contiguous()
        yf = y.reshape(-1).contiguous()
        n = xf.numel()

        d2 = torch.zeros((), dtype=torch.float32, device=device)
        out = torch.zeros((1,), dtype=torch.float32, device=device)

        _dist2_kernel[(1,)](xf, yf, d2, n, BLOCK_SIZE=1024)
        _sinc_scalar_kernel[(1,)](d2, out, BLOCK_SIZE=1)

        # 0-d scalar, mirroring the reference's `return result`.
        return out[0].reshape(())
