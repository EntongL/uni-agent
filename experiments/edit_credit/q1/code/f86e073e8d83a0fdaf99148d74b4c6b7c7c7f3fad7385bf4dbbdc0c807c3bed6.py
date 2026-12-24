import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_base(base, exp):
    # elementwise pow via exp(exp*ln(base)); base>=0 here
    return tl.exp(exp * tl.log(base))


@triton.jit
def _norm_argmin_kernel(X, OUT, p,
                        n_cols,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x = tl.load(X + row * n_cols + offs, mask=mask, other=0.0)
    x = x.to(tl.float64)

    # p-norm: (sum |x|^p)^(1/p); p is a positive float scalar
    absx = tl.abs(x)
    pow_p = tl.where(absx == 0.0, 0.0, _pow_base(absx, p))
    sum_pow = tl.sum(pow_p, 0)
    norm = _pow_base(sum_pow, 1.0 / p)
    norm = tl.where(norm == 0.0, 1.0, norm)

    xn = x / norm
    xn = xn.to(tl.float32)

    min_val = tl.min(tl.where(mask, xn, float('inf')), 0)
    is_min = (xn == min_val) & mask
    idx = tl.where(is_min, offs, BLOCK_SIZE)
    argmin = tl.min(idx, 0)

    tl.store(OUT + row, argmin)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _norm_argmin_kernel[(n_rows,)](x, out, self.p, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
