import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_unsqueeze_kernel(xp, yp, op, N, D, sx0, sx1, sy0, sy1, s,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * D
    mask = offs < total
    i = offs // D
    k = offs % D
    # Elementwise multiply of the two 2D operands, scaled, computed in Triton.
    xv = tl.load(xp + i * sx0 + k * sx1, mask=mask)
    yv = tl.load(yp + i * sy0 + k * sy1, mask=mask)
    out = xv * yv * s
    tl.store(op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        if isinstance(scaling_factor, torch.Tensor):
            scaling_factor = float(scaling_factor.item())
        else:
            scaling_factor = float(scaling_factor)

        # x, y are 2D (N, D).  Do the multiply + scale in Triton over the raw
        # contiguous buffers (no expand / broadcast of the inputs); the host
        # only allocates the output buffer and applies a no-op shape normalise.
        N, D = x.shape
        out = torch.empty((N, D), dtype=x.dtype, device=x.device)
        total = N * D
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_unsqueeze_kernel[grid](x, y, out, N, D,
                                    x.stride(0), x.stride(1),
                                    y.stride(0), y.stride(1),
                                    scaling_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(N, D)
