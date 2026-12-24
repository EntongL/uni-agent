import torch
import triton
import triton.language as tl


@triton.jit
def _add_nan_to_num_kernel(x_ptr, y_ptr, out_ptr, scale, n, fmax,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    # other=0.0: masked lanes contribute exactly 0 (no NaN); a fully-masked tail
    # tile reads nothing out of bounds, so the tail cannot inject NaN.
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    y = tl.load(y_ptr + offs, mask=m, other=0.0)
    s = (x + y).to(tl.float32)
    # Map NaN -> 0.0 and clamp into [-fmax, fmax] so +inf -> +fmax, -inf -> -fmax;
    # every finite value is preserved exactly.
    s = tl.where(s != s, 0.0, s)
    s = tl.minimum(s, fmax)
    s = tl.maximum(s, -fmax)
    r = s * scale
    tl.store(out_ptr + offs, r, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        xf = x.contiguous()
        yf = y.contiguous()
        out = torch.empty_like(xf)
        n = x.numel()
        BM = 1024
        grid = (triton.cdiv(n, BM),)
        _add_nan_to_num_kernel[grid](xf, yf, out, self.scale_factor, n,
                                     float(torch.finfo(torch.float32).max),
                                     BLOCK_SIZE=BM)
        return out.view_as(x)
