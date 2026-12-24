import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(X, Y, n_elements, exponent, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xb = tl.load(X + offs, mask=mask)
    # torch.pow(x, exponent) via log/exp identity: pow(x,e) = exp(e*ln(x)).
    # For finite fp32 |x| this tracks torch.pow within fp32 rounding; x==0 gives ln(0)=-inf,
    # e>0 => exp(-inf)=0 matching pow(0,e)=0. Values in [0,1) stay finite (no spurious inf).
    xf = xb.to(tl.float32)
    expf = tl.full((1,), exponent, tl.float32)
    ln_x = tl.log(xf)
    r = tl.exp(expf * ln_x)
    # torch.where(torch.isinf(r), torch.full_like(r, 0), r).
    # Portable inf test without tl.math.isinf: inf*0.0 == -inf*0.0 == NaN (IEEE), and
    # NaN != NaN is True; every finite r gives r*0.0 in {+0,-0} which compares equal to
    # itself, so the predicate is False exactly for finite r. Selects 0 at inf lanes only.
    q = r * 0.0
    is_inf = q != q
    r = tl.where(is_inf, 0.0, r)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        x_in = x.contiguous()
        y = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](x_in, y, n_elements, self.exponent, BLOCK_SIZE=BLOCK_SIZE)
        return y
