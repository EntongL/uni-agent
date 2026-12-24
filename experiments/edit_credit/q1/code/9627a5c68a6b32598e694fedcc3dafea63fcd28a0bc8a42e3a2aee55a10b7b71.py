import torch
import triton
import triton.language as tl


@triton.jit
def _acos_expm1_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # y = expm1(x) = exp(x) - 1
    y = tl.exp(x) - 1.0

    # acos(y) = 2 * atan2(sqrt(1 - y^2), 1 + y)
    one_plus_y = 1.0 + y
    one_minus_y2 = 1.0 - y * y
    one_minus_y2 = tl.maximum(one_minus_y2, 0.0)
    s = tl.sqrt(one_minus_y2)

    # atan2(s, one_plus_y) via log2/exp2/sqrt/cos/sin
    r = tl.sqrt(s * s + one_plus_y * one_plus_y)
    t = tl.log2(r)
    e = tl.exp2(t)
    c = s / e
    sn = one_plus_y / e
    theta = tl.cos(t) * c + tl.sin(t) * sn
    theta = tl.where(theta < 0.0, theta + 3.141592653589793, theta)
    out = 2.0 * theta

    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_expm1_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
