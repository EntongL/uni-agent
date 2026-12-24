import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, p, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + cols)
    # p-norm normalize along dim=1
    norm = tl.sum(tl.pow(tl.abs(x), p)) / N
    # F.normalize uses x / max(norm, eps) where norm is (sum|x|^p)^(1/p)
    # Actually F.normalize: x / max(||x||_p, eps)
    # ||x||_p = (sum |x|^p) ** (1/p)
    norm_p = tl.sum(tl.pow(tl.abs(x), p))
    norm_val = tl.math.pow(norm_p, 1.0 / p)
    eps = 1e-12
    norm_val = tl.maximum(norm_val, eps)
    x_norm = x / norm_val
    # argmin
    min_val = tl.min(x_norm)
    min_idx = tl.argmin(x_norm)
    tl.store(out_ptr + row, min_idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        N = x.shape[1]
        # N must be power of 2 for tl.arange
        _normalize_argmin_kernel[(x.shape[0],)](x, out, self.p, N)
        return out
