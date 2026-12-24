import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, M, N: tl.constexpr, p):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, N)
    x = tl.load(base + offs)
    xp = tl.abs(x)
    # |x|^p = exp(p * log(|x|))  -- avoids tl.power which is unavailable
    norm = tl.sum(tl.exp(p * tl.log(xp)))
    denom = tl.exp((1.0 / p) * tl.log(norm))
    denom = tl.where(denom == 0.0, 1.0, denom)
    xn = x / denom
    mn = tl.min(xn)
    idx = tl.min(tl.where(xn == mn, offs, N))
    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        _normalize_argmin_kernel[(M,)](x, out, M, N, float(self.p))
        return out
