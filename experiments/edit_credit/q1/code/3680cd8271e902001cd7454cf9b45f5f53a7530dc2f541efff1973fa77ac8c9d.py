import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) for x in [0,1]:  acos(x) = pi/4 + asin(t),  t = 2x - 1 in [-1,1]
    # asin(t) via Taylor series around 0 (converges for |t|<=1).
    t = 2.0 * x - 1.0
    t2 = t * t
    # sum_{k=0..9} C_k * t^(2k+1), C_k = binom(2k,k)/( (2k+1) * 4^k )
    term = t
    asin_t = term
    for k in tl.static_range(1, 10):
        # C_k / C_{k-1} = ( (2k-1) / (2k) )^2 * (1/(2k+1))
        kk = tl.full([1], k, dtype=tl.float32)
        ratio = ((2.0 * kk - 1.0) / (2.0 * kk)) * ((2.0 * kk - 1.0) / (2.0 * kk)) / (2.0 * kk + 1.0)
        term = term * t2 * ratio
        asin_t = asin_t + term
    y = tl.maximum(0.7853981633974483 + asin_t, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
