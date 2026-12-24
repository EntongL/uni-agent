import torch
import triton
import triton.language as tl


@triton.jit
def _acos_expm1_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # y = expm1(x) = exp(x) - 1
    ex = tl.exp(x)
    y = ex - 1.0

    # acos(y) = 2 * atan2(1, ex)  (valid for y in [-1, 1], i.e. x <= 0)
    # atan2(1, ex) = atan(1/ex) for ex > 0
    r = 1.0 / ex
    ar = tl.abs(r)
    t = (ar - 1.0) / (ar + 1.0)
    t2 = t * t
    p = t * (1.0 + t2 * (-0.3333333333333333 + t2 * (0.2 - t2 * (0.14285714285714285 - 0.11111111111111111 * t2))))
    u = ar / (1.0 - t * ar)
    u2 = u * u
    q = u * (1.0 + u2 * (-0.3333333333333333 + u2 * (0.2 - u2 * (0.14285714285714285 - 0.11111111111111111 * u2))))
    atanr = p + q
    atanr = tl.where(r < 0.0, -atanr, atanr)
    res = 2.0 * atanr
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        if n == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_expm1_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
