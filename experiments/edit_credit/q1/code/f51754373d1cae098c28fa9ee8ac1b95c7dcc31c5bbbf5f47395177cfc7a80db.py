import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    one = tl.full((), 1.0, x.dtype)
    two = tl.full((), 2.0, x.dtype)
    ln2 = tl.full((), 0.6931471805599453, x.dtype)

    # ---- acos(x) = 2 * arctan(t), t = sqrt((1 - x) / (1 + x)) ----
    t = tl.sqrt((one - x) / (one + x))
    # arctan(t) = arctan(t / (1 + sqrt(1 + t^2))) + pi/4  (reduced arg in [0, 0.4142])
    t2 = t * t
    s = tl.sqrt(one + t2)
    u = t / (one + s)
    u2 = u * u
    # arctan(u) = u - u^3/3 + u^5/5 - u^7/7 + u^9/9 - u^11/11
    arctan_u = u * (one - u2 * (one / 3.0 - u2 * (one / 5.0 - u2 * (one / 7.0 - u2 * (one / 9.0 - u2 * (one / 11.0))))))
    quarter_pi = tl.full((), 0.7853981633974483, x.dtype)
    a = two * (arctan_u + quarter_pi)  # a = acos(x) in (0, pi/2]

    # ---- log2(a) = floor(log2(a)) + log2m(z), z = a / 2^k - 1 in [0, 0.5) ----
    # log2m(z) = ln(1+z)/ln2 = (z - z^2/2 + z^3/3 - z^4/4 + z^5/5 - z^6/6) / ln2
    # k = floor(log2(a)) via exp2(floor(log2(exp2(log2(a)))))  (exp2/log2 are exact inverses)
    k = tl.floor(tl.log2(tl.exp2(tl.log2(a))))
    z = a * tl.exp2(-k) - one
    z2 = z * z
    # ln(1+z) = z - z^2/2 + z^3/3 - z^4/4 + z^5/5 - z^6/6
    ln1pz = z * (one - z * (one / 2.0 - z * (one / 3.0 - z * (one / 4.0 - z * (one / 5.0 - z * (one / 6.0))))))
    log2m = ln1pz / ln2
    r = k + log2m
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_log2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
