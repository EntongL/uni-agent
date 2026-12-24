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
    # p-norm normalization along dim 1
    norm = tl.sum(tl.abs(x) ** p) ** (1.0 / p)
    x_norm = x / norm
    # argmin along dim 1
    min_val = tl.min(x_norm, axis=0)
    # find index of first occurrence of min
    eq = (x_norm == min_val) & mask
    # argmin: index of first min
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
