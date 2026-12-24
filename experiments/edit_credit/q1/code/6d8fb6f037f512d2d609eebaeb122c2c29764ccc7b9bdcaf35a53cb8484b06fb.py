import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # L2 normalization along dim=1: x / ||x||_2
    # argmin is invariant to positive scaling, so we can just argmin x directly
    # But we need to match reference exactly: normalize then argmin
    # Since normalize divides by positive scalar, argmin(normalized) == argmin(x)
    # So we can just compute argmin of x directly
    min_val = tl.min(x, axis=0)
    eq = (x == min_val) & mask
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
        _normalize_argmin_kernel[(x.shape[0],)](x, out, N, BLOCK=BLOCK)
        return out
