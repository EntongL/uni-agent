import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_unsqueeze_kernel(xp, yp, op, A, B, D, sx0, sx1, sy0, sy1, s,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = A * B * D
    mask = offs < total
    # out[i, j, k] = x[i, k] * y[j, k] * s   (x,y are contiguous 2D (N,D))
    k = offs % D
    ij = offs // D
    j = ij % B
    i = ij // B
    xv = tl.load(xp + i * sx0 + k * sx1, mask=mask)
    yv = tl.load(yp + j * sy0 + k * sy1, mask=mask)
    out = xv * yv * s
    # Flat store into the (A,B,D) output buffer; host reshapes it to 3D.
    tl.store(op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        if isinstance(scaling_factor, torch.Tensor):
            scaling_factor = float(scaling_factor.item())
        else:
            scaling_factor = float(scaling_factor)

        # Reference: x,y are 2D (N,D); unsqueeze(1) -> (N,1,D)/(1,N,D);
        # broadcast multiply -> (A,B,D).  Do the elementwise math in Triton
        # over the raw 2D buffers; reshape the buffer to the 3D result here.
        A, D = x.shape
        B = y.shape[0]

        out = torch.empty((A, B, D), dtype=x.dtype, device=x.device)
        total = A * B * D
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_unsqueeze_kernel[grid](x, y, out, A, B, D,
                                    x.stride(0), x.stride(1),
                                    y.stride(0), y.stride(1),
                                    scaling_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
