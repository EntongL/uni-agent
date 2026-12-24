import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(X, OUT, p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * BLOCK_SIZE + offs).to(tl.float32)
    xp = tl.exp(p * tl.log(tl.abs(x)))
    norm = tl.exp(tl.log(tl.sum(xp, axis=0)) / p)
    norm = tl.where(norm == 0.0, 1.0, norm)
    xn = x / norm
    min_val = tl.min(xn, axis=0)
    argmin_idx = tl.min(tl.where(xn == min_val, offs, BLOCK_SIZE), axis=0)
    tl.store(OUT + row, argmin_idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.int64)
        BLOCK_SIZE = x.shape[1]
        _normalize_argmin_kernel[(x.shape[0],)](x, out, self.p, BLOCK_SIZE=BLOCK_SIZE)
        return out
