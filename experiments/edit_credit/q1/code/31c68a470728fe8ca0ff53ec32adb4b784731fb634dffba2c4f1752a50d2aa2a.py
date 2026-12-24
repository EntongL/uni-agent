import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, p, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # p-norm normalization along dim=1 using exp/log to avoid **
    # norm = (sum(|x|^p))^(1/p)
    # For p=2: norm = sqrt(sum(x^2))
    # Use tl.math.exp and tl.math.log for general p
    abs_x = tl.abs(x)
    # Compute |x|^p using exp(p * log(|x|))
    log_abs_x = tl.math.log(abs_x + 1e-30)
    xp = tl.math.exp(p * log_abs_x)
    norm = tl.math.exp((1.0 / p) * tl.math.log(tl.sum(xp)))
    x_norm = x / norm
    # argmin along dim 1
    min_val = tl.min(x_norm, axis=0)
    eq = (x_norm == min_val) & mask
    idx = tl.min(tl.where(eq, cols, N), axis=0)
    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(x.shape[0],)](x, out, N, self.p, BLOCK=BLOCK)
        return out
