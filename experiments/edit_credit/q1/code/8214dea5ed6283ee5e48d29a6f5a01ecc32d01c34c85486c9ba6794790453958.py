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
    # p-norm normalization along dim 1
    norm = tl.sum(tl.power(tl.abs(x), p)) / N
    # F.normalize uses sqrt of sum for p=2; general: x / (sum|x|^p)^(1/p)
    # Actually F.normalize: x / ||x||_p where ||x||_p = (sum|x|^p)^(1/p)
    norm_p = tl.sum(tl.power(tl.abs(x), p))
    scale = tl.power(norm_p, 1.0 / p)
    x_norm = x / scale
    # argmin
    min_val = tl.min(x_norm, axis=0)
    # find index of first min
    eq = (x_norm == min_val) & mask
    # get first index where eq is true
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
