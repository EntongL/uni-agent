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
    fin = tl.isfinite(s)
    fmax = tl.cast(3.4028234663852886e38, s.dtype)
    fmin = tl.cast(-3.4028234663852886e38, s.dtype)
    pos_inf = (s == tl.cast(float('inf'), s.dtype))
    neg_inf = (s == tl.cast(float('-inf'), s.dtype))
    # nan_to_num: nan->0, +inf->max_float, -inf->min_float, finite unchanged
    zc = tl.cast(0.0, s.dtype)
    s = tl.where(fin, s, zc)
    s = tl.where(pos_inf, fmax, s)
    s = tl.where(neg_inf, fmin, s)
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
