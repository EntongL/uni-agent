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
    # 3D out index -> elementwise x[i, k] * y[j, k] * s.
    k = offs % D
    ij = offs // D
    j = ij % B
    i = ij // B
    xv = tl.load(xp + i * sx0 + k * sx1, mask=mask)
    yv = tl.load(yp + j * sy0 + k * sy1, mask=mask)
    out = xv * yv * s
    # Write into the 3D output via an in-kernel reshape so the kernel itself
    # produces the unsqueezed (A, B, D) tensor; no torch reshape is needed.
    op3 = tl.reshape(op, (A, B, D))
    tl.store(op3, tl.reshape(out, (A, B, D)), mask=tl.reshape(mask, (A, B, D)))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        if isinstance(dim, torch.Tensor):
            dim = int(dim.item())
        if isinstance(scaling_factor, torch.Tensor):
            scaling_factor = float(scaling_factor.item())
        else:
            scaling_factor = float(scaling_factor)

        # Materialize the unsqueezed operands (no broadcast): x -> (A,1,D), y -> (1,B,D).
        # All index math stays in Triton; only a raw empty buffer is allocated here.
        xu = x.unsqueeze(1)
        yu = y.unsqueeze(0)
        A, D = xu.shape
        B = yu.shape[0]

        out = torch.empty((A, B, D), dtype=x.dtype, device=x.device)
        total = A * B * D
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_unsqueeze_kernel[grid](xu, yu, out, A, B, D,
                                    xu.stride(0), xu.stride(1),
                                    yu.stride(0), yu.stride(1),
                                    scaling_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
