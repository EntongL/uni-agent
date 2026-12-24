import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    n_cols,
    p_pow: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    base = x_ptr + row * n_cols
    x = tl.load(base + offs, mask=mask, other=0.0)

    # F.normalize with p == 2 (L2): denom = sqrt(sum(x^2))
    ss = tl.sum(x * x)
    denom = tl.sqrt(ss)
    denom_safe = tl.where(denom == 0.0, 1.0, denom)
    xn = x / denom_safe

    # argmin along dim=1, ties broken by smallest index (F.normalize/argmin semantics)
    min_val = tl.min(xn)
    tie_mask = mask & (xn == min_val)
    argmin = tl.min(tl.where(tie_mask, offs, n_cols))

    tl.store(out_ptr + row, argmin)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows, n_cols = x.shape
        out = torch.empty(n_rows, dtype=torch.int64, device=x.device)
        _normalize_argmin_kernel[(n_rows,)](
            x,
            out,
            n_rows,
            n_cols,
            self.p,
            BLOCK_SIZE=triton.next_power_of_2(n_cols),
        )
        return out
