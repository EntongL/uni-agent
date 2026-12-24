import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(xp, yp, op, N, D, BS: tl.constexpr):
    # Each program handles one flat position j in [0, D). x is read broadcast
    # from a flat vector of length D (scalar==0), or from a flat row-major
    # [R, D] tensor (scalar==1, element p is x[p // D]).
    pid = tl.program_id(0)
    j = pid * BS + tl.arange(0, BS)
    mask = j < D
    xb = tl.load(xp + j, mask=mask)
    yb = tl.load(yp + pid * D + j, mask=mask)
    s = xb + yb
    finite = tl.isfinite(s)
    vals = tl.where(finite, s, tl.zeros_like(s))
    tl.atomic_add(op + (j // D), vals, mask=finite)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = int(scalar)

    def forward(self, x, y):
        if self.scalar == 0:
            # nansum over dim 0: x must have ndim 1 (or be a single-row [1, D]).
            # Elementwise add is broadcast [1, D] + [D] -> [D]; result shape (D,).
            xrow = torch.reshape(x, (1, -1)).contiguous()
            yf = torch.reshape(y, (-1,)).contiguous()
            D = yf.shape[0]
            out = torch.zeros((D,), device=x.device, dtype=x.dtype)
            _nansum_kernel[(triton.cdiv(D, 256),)](xrow, yf, out, 1, D, 256)
            return out
        # scalar == 1: nansum over dim 1 of [R, D]; result shape (R,).
        xflat = torch.reshape(x, (-1,)).contiguous()
        yflat = torch.reshape(y, (-1,)).contiguous()
        N = yflat.numel()
        R = xflat.numel() // N
        D = N // R
        out = torch.zeros((R,), device=x.device, dtype=x.dtype)
        _nansum_kernel[(triton.cdiv(D, 256),)](xflat, yflat, out, R, D, 256)
        return out
