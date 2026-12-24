import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_nanto_num_mul_kernel(x_ptr, y_ptr, out_ptr, N,
                                    scale_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.load(y_ptr + offs, mask=mask)
    s = xv + yv
    # nan_to_num(x, 0.0, +inf, -inf) semantics:
    #   +inf -> fmax, -inf -> fmin, nan -> 0, finite unchanged.
    # Clamp inf via isinf + sign (bitwise exact fp32 fmax/fmin).
    isinf = tl.isinf(s)
    neg_inf = isinf & (s < 0)
    pos_inf = isinf & (s > 0)
    zc = tl.cast(0.0, s.dtype)
    fmax = tl.cast(3.4028234663852886e38, s.dtype)
    fmin = tl.cast(-3.4028234663852886e38, s.dtype)
    s = tl.where(pos_inf, fmax, s)
    s = tl.where(neg_inf, fmin, s)
    # NaN -> 0.0 (finite and inf already settled; only nan remains here)
    s = tl.where(tl.isnan(s), zc, s)
    r = s * scale_factor
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = float(scale_factor)

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fused_add_nanto_num_mul_kernel[grid](
            x, y, out, N, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
