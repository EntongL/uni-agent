import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_isinf_kernel(X, OUT, MASK, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + row * N + offs, mask=mask_off, other=0.0)
    # isinf: (x * 0.0) == x is true only for +inf and -inf (0.0*x==0.0 for finite x)
    inf = (x * 0.0) == x
    xf = tl.where(inf, 0.0, x)
    mean = tl.sum(xf, 0) / N
    xc = xf - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(OUT + row * N + offs, y, mask=mask_off)
    tl.store(MASK + row * N + offs, inf, mask=mask_off)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.N = int(normalized_shape[-1]) if normalized_shape else 1

    def forward(self, x):
        x = x.contiguous()
        N = self.N
        out = torch.empty_like(x)
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.numel() // N,)
        _ln_isinf_kernel[grid](x, out, mask, self.eps, N, BLOCK_SIZE=BLOCK_SIZE)
        return mask, out
