import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    nrm = tl.sqrt(tl.sum(tl.square(x), 0))
    y = x / nrm
    # argmin over dim 1: ties broken by smallest index (first occurrence)
    valid = mask
    vals = tl.where(valid, y, float("inf"))
    mn = tl.min(vals, 0)
    is_min = (vals == mn) & valid
    idx = tl.where(is_min, offs, BLOCK_SIZE)
    argmin = tl.min(idx, 0)
    tl.store(out_ptr + row, argmin)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
