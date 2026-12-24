import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, p, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # For p=2: norm = sqrt(sum(x^2)), x_norm = x / norm
    # General: norm = (sum(|x|^p))^(1/p)
    # Use: |x|^p = exp(p * log(|x|)) but for p=2 just x*x
    abs_x = tl.abs(x)
    # Compute |x|^p using exp/log for generality
    # For p=2, this is just x*x which is faster
    if p == 2:
        norm_p = tl.sum(x * x)
        scale = tl.sqrt(norm_p)
    else:
        # general case: use exp(p * log(abs_x))
        log_abs = tl.log(abs_x + 1e-12)
        xp = tl.exp(p * log_abs)
        norm_p = tl.sum(xp)
        log_norm = tl.log(norm_p) / p
        scale = tl.exp(log_norm)
    x_norm = x / scale
    # argmin: find index of minimum value
    min_val = tl.min(x_norm, axis=0)
    eq = (x_norm == min_val) & mask
    idx = tl.where(eq, cols, BLOCK_N)
    result = tl.min(idx, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(x.shape[0],)](x, out, N, self.p, BLOCK_N=BLOCK_N)
        return out
