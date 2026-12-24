import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, OUT,
                    R: tl.constexpr,  # reduction length (contiguous, innermost)
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # one program per output row
    base = pid * R

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in tl.range(0, R, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < R
        val = tl.load(X + base + idx, mask=mask, other=0.0)
        e = tl.math.erf(val)
        # torch.any: nonzero after erf  <=>  x != 0
        nz = (e != 0.0).to(tl.float32)
        acc += nz
    anyval = (tl.sum(acc) > 0.0).to(tl.float32)
    tl.store(OUT + pid, anyval)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.erf(x); torch.any(x, dim=1)  ->  reduce axis index 1.
        # Move axis 1 to the innermost (contiguous) position, run a per-row
        # Triton reduction, then reshape the result back to the reference
        # output layout (input shape with dim 1 removed).
        ndim = x.dim()

        if ndim == 2:
            B, R = x.shape
            xr = x.reshape(B, R)
            out_shape = (B,)
        elif ndim == 1:
            B, R = 1, x.numel()
            xr = x.reshape(B, R)
            out_shape = (1,)
        else:
            s = list(x.shape)
            out_shape = tuple(s[:1] + s[2:])  # shape with dim 1 removed
            perm = [0] + list(range(2, ndim)) + [1]  # move dim1 to last
            xp = x.permute(perm).contiguous()
            R = s[1]
            B = x.numel() // R
            xr = xp.reshape(B, R)

        xrc = xr.contiguous()
        out = torch.empty((B,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        _erf_any_kernel[(B,)](xrc, out, R, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(out_shape)
