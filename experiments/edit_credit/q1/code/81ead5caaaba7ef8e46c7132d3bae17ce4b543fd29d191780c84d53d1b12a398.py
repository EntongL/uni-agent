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

    # acos(x) = 2 * arctan(t),  t = sqrt((1 - x) / (1 + x))
    one = tl.full((), 1.0, x.dtype)
    two = tl.full((), 2.0, x.dtype)
    t = tl.sqrt((one - x) / (one + x))

    # arctan(t) via exact range reduction + Taylor series (no trig ops).
    # arctan(t) = arctan(t / (1 + sqrt(1 + t^2))) + pi/4,  reduced arg in [0, 0.4142]
    t2 = t * t
    s = tl.sqrt(one + t2)
    u = t / (one + s)
    u2 = u * u
    # arctan(u) = u - u^3/3 + u^5/5 - u^7/7 + u^9/9 - u^11/11
    arctan_u = u * (one - u2 * (one / 3.0 - u2 * (one / 5.0 - u2 * (one / 7.0 - u2 * (one / 9.0 - u2 * (one / 11.0))))))
    quarter_pi = tl.full((), 0.7853981633974483, x.dtype)
    arctan_t = arctan_u + quarter_pi

    a = two * arctan_t
    # log2(a) = ln(a) / ln(2)
    ln2 = tl.full((), 0.6931471805599453, x.dtype)
    r = tl.log(a) / ln2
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
