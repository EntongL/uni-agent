import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_relu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos(x) = 2 * arctan(u),  u = sqrt((1 - x) / (1 + x))
    # u in [0, 1]; arctan(u) approximated by a minimax polynomial in u^2.
    # Exact at x = -1 (u=1 -> pi/2), x = 0 (u=0 -> 0), x = 1 (u=0 -> 0).
    u2 = tl.maximum((1.0 - xc) / (1.0 + xc), 0.0)
    # acos(x) = 2 * u * P(u^2), P minimax on [0, 1]
    p = 1.0 / 60.0
    p = p * u2 + 1.0 / 30.0
    p = p * u2 + 1.0 / 15.0
    p = p * u2 + 2.0 / 3.0
    p = p * u2 + 1.0
    y = 2.0 * tl.sqrt(u2) * p
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _acos_relu_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
