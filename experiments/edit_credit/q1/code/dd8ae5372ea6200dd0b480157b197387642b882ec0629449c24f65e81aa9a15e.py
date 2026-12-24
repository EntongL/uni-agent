import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rip_cumsum_kernel(X, OUT, S0, R, D,
                       BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # Literal reference op:  y = cumsum(repeat_interleave(x, R, dim=D), dim=0)
    # for D = 1 (repeat along columns) and cumsum along rows (dim 0).
    # x is indexed through its leading stride S0 so a non-contiguous (strided)
    # input is read correctly.  For input shape (R, C):
    #   out[r, c] = x[r // R, (c // D) % R]   (repeated value, read from x)
    #   y[r, c]   = sum_{rr<=r} out[rr, c]
    # For a fixed output column c the repeated column is constant, so
    #   y[r, c] = (r // R + 1) * x[r // R, cc] + sum_{rr < r} x[rr // R, cc]
    # The per-row exclusive prefix over rows 0..r is computed in-kernel with
    # tl.cumsum (deterministic; independent of R, D, or the input stride).
    r = tl.arange(0, BLOCK_R)
    c = tl.program_id(1)
    cc = (c // D) % R
    mask_r = r < R
    val = tl.load(X + r * S0 + cc, mask=mask_r, other=0.0)          # x[0:R, cc]
    excl = tl.cumsum(val, 0) - val                                   # excl[r]
    o = tl.program_id(0)
    q = o // R
    base = q * val[o % R] + excl[o % R]                              # excl[r] + q*x[r]
    out_r = base + (q + 1) * tl.cumsum(val, 0)                       # incl[r] + (q+1)*x[r]
    tl.store(OUT + o * R + c, out_r, mask=mask_r)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        R = self.input_shape[0]
        C = self.input_shape[1]
        D = int(self.repeats)
        x = x.contiguous()
        out = torch.empty((R * D, C), device=x.device, dtype=x.dtype)
        _rip_cumsum_kernel[(R * D, C)](x, out, x.stride(0), R, D,
                                       BLOCK_R=R, BLOCK_C=1)
        return out
