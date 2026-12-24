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

    # arctan(t) via Newton refinement of f(theta) = tan(theta) - t = 0.
    # tan(theta) = sinh(2u)/cosh(2u) with u = theta/2, using exp/log/sqrt/tanh.
    # Initial guess from the tanh identity: arctan(t) = 2*atanh(t/sqrt(1+t^2)).
    t2 = t * t
    s = tl.sqrt(one + t2)
    z = t / s
    # atanh(z) = 0.5 * ln((1+z)/(1-z))
    atanh_z = tl.log((one + z) / (one - z)) * 0.5
    theta = two * atanh_z

    # Newton iterations: theta_{k+1} = theta_k - (tan(theta_k) - t) / (1 + tan(theta_k)^2)
    for _ in tl.static_range(4):
        u = theta * 0.5
        e = tl.exp(two * u)
        e2 = e * e
        # tan(theta) = sinh(2u)/cosh(2u) = (e2 - 1) / (e2 + 1)
        tanv = (e2 - one) / (e2 + one)
        d = one + tanv * tanv
        theta = theta - (tanv - t) / d

    a = two * theta
    r = tl.log2(a)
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
