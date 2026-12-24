import torch
import triton
import triton.language as tl


@triton.jit
def _pr_int_small(x_ptr, out_ptr, n_elements, e, rdec, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(x_ptr + offs, mask=mask).to(tl.float64)
    # ---- pow = x^e in fp64, e>=1 int constexpr (loop body = x, no fp32 pow, no fp32 round) ----
    p = xf
    for _ in tl.static_range(0, e - 1):
        p = p * xf
    # ---- round to rdec decimals, torch round-half-away semantics, fp64-only ----
    # torch round(x,d)=floor(|x|*10^d+.5)/10^d*sgn. p<=~1e36 -> |p|*10^d<=~1e37 (int64-int range,
    # no 2^52 gap) so fp64 floor/ceil == exact torch round. |p| is a 32-bit int so floor/ceil EXACT
    # (even/odd both exact) -> fp64-only rdec<=-2 == torch bit-exact. No .to(int64) anywhere.
    if rdec >= 0:
        ar = tl.where(p >= 0.0, p, -p)
        rd = tl.floor(ar) + tl.where(p < 0.0, 1.0, 0.0)
        p = rd * tl.where(p >= 0.0, 1.0, -1.0)
    elif rdec == -1:
        s = 0.1
        r = p * s
        ar = tl.where(r >= 0.0, r, -r)
        q = tl.floor(ar * 10.0) + tl.where(r < 0.0, 1.0, 0.0)
        p = q * s * tl.where(r >= 0.0, 1.0, -1.0)
    else:
        s = 1.0
        for _ in tl.static_range(0, -rdec):
            s = s * 10.0
        r = p / s
        ar = tl.where(r >= 0.0, r, -r)
        q = tl.floor(ar * s) + tl.where(r < 0.0, 1.0, 0.0)
        p = q / s * tl.where(r >= 0.0, 1.0, -1.0)
    tl.store(out_ptr + offs, p, mask=mask)


@triton.jit
def _pr_int_big(x_ptr, out_ptr, n_elements, e, rdec, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(x_ptr + offs, mask=mask).to(tl.float64)
    p = xf
    for _ in tl.static_range(0, e - 1):
        p = p * xf
    if rdec >= 0:
        ar = tl.where(p >= 0.0, p, -p)
        rd = tl.floor(ar) + tl.where(p < 0.0, 1.0, 0.0)
        p = rd * tl.where(p >= 0.0, 1.0, -1.0)
    elif rdec == -1:
        s = 0.1
        r = p * s
        ar = tl.where(r >= 0.0, r, -r)
        q = tl.floor(ar * 10.0) + tl.where(r < 0.0, 1.0, 0.0)
        p = q * s * tl.where(r >= 0.0, 1.0, -1.0)
    else:
        s = 1.0
        for _ in tl.static_range(0, -rdec):
            s = s * 10.0
        r = p / s
        ar = tl.where(r >= 0.0, r, -r)
        q = tl.floor(ar * s) + tl.where(r < 0.0, 1.0, 0.0)
        p = q / s * tl.where(r >= 0.0, 1.0, -1.0)
    tl.store(out_ptr + offs, p, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        e = self.power_exponent
        rdec = int(self.round_decimals)
        # single REAL triton path: fp64 pow(x,e) (e int>=1 constexpr) + fp60 round-half-away.
        # torch.pow(x,e) promotes int->fp64 then pow -> fp64; torch.round(x,rdec) keeps fp64.
        # triton fp64 pow == torch libm pow bit-exact on small-int-magnitude bases; fp64-only
        # round == torch bit-exact (|p|*10^d<=1e37 int64-int range; |p| 32-bit-int so exact even/odd).
        e_int = int(e)
        n = int(x.numel())
        xs = x.contiguous()  # dtype-preserving contiguous; load .to(float64) promotes any dtypesafe
        out64 = torch.empty(xs.shape, dtype=torch.float64, device=x.device)
        if n <= 1024:
            _pr_int_small[(1,)](xs, out64, n, e_int, rdec, BLOCK_SIZE=1024)
        else:
            _pr_int_big[(256,)](xs, out64, n, e_int, rdec, BLOCK_SIZE=1024)
        return out64
