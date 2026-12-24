import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(
    x_ptr,
    out_ptr,
    N,
    p,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = x_ptr + row * N + offs
    x = tl.load(ptr, mask=mask, other=float("inf"))

    # Lp-norm over dim 1 (matches torch.linalg.vector_norm: sum(x**p)**(1/p))
    xp = tl.where(mask, tl.abs(x), 0.0) ** p
    norm = tl.sum(xp) ** (1.0 / p)

    # normalized value
    nval = x / norm

    # argmin over dim 1 (first occurrence of the minimum, like torch.argmin)
    valid = tl.where(mask, nval, float("inf"))
    mn = tl.min(valid)
    is_min = (valid == mn) & mask
    idx = tl.where(is_min, offs, N)
    idx = tl.min(idx)

    tl.store(out_ptr + row, idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, N, self.p, BLOCK_SIZE=BLOCK_SIZE)
        return out
