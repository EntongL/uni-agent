import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_broadcast_kernel(xp, yp, op, A, B, D, sx0, sx1, sy0, sy1, scaling,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = A * B * D
    mask = offs < total
    # out[a, b, d] = x_row[a] * y_row[b] * scaling
    d = offs % D
    t = offs // D
    b = t % B
    a = t // B
    xv = tl.load(xp + a * sx0 + d * sx1, mask=mask)
    yv = tl.load(yp + b * sy0 + d * sy1, mask=mask)
    out = xv * yv * scaling
    tl.store(op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x3 = x.unsqueeze(dim)
        y3 = y.unsqueeze(dim)
        out = x3 * y3 * scaling_factor
        A, B, D = out.shape
        # which output axis each input contributes to
        xa = 0 if x3.shape[0] != 1 else 1
        ya = 0 if y3.shape[0] != 1 else 1
        sx0 = x3.stride(xa)
        sx1 = x3.stride(2)
        sy0 = y3.stride(ya)
        sy1 = y3.stride(2)
        total = A * B * D
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        res = torch.empty((A, B, D), dtype=out.dtype, device=out.device)
        _mul_broadcast_kernel[grid](x, y, res, A, B, D, sx0, sx1, sy0, sy1,
                                    scaling_factor, BLOCK_SIZE=BLOCK_SIZE)
        return res
