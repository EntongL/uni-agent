import torch
import triton
import triton.language as tl


@triton.jit
def _rank_kernel(X, RANK, D, BR: tl.constexpr, BLOCK_C: tl.constexpr):
    # rank stored row-major, row length BR: local rank of the BR rows in this block
    r0 = tl.program_id(0) * BR
    c0 = tl.program_id(1) * BLOCK_C
    ri = r0 + tl.arange(0, BR)
    ci = c0 + tl.arange(0, BLOCK_C)
    cmask = ci < D
    xi = tl.load(X + ri[:, None] * D + ci[None, :], mask=cmask[None, :], other=float("inf"))   # [BR, BC] value of row i at col c
    xj = tl.load(X + ci[:, None] * D + ri[None, :], mask=cmask[:, None], other=float("inf"))   # [BC, BR] value of row j at col c
    lt = xi < xj
    eq = xi == xj
    ktj = ci[None, :] < ci[:, None]
    m = (lt | (eq & ktj)) & cmask[None, :]
    tl.store(RANK + (r0 + tl.arange(0, BR))[:, None] * BR + ci[None, :], m.to(tl.int32), mask=cmask[None, :])


@triton.jit
def _out_kernel(RANK, OUT, D, BR: tl.constexpr, BLOCK_C: tl.constexpr):
    r0 = tl.program_id(0) * BR
    ci = tl.arange(0, BLOCK_C)
    ri = tl.arange(0, BR)
    cmask = ci < D
    rk = tl.load(RANK + (r0 + ri)[:, None] * BR + ci[None, :], mask=cmask[None, :], other=0)
    cnt = tl.sum(tl.where(rk == 1, 1, 0), 1)          # [BR]
    sidx = tl.sum(tl.where(rk == 1, ci[None, :].to(tl.int32), 0), 1)
    outv = tl.sin((sidx - cnt + 1).to(tl.float32))    # [BR]
    tl.store(OUT + (r0 + ri)[:, None] * D + ci[None, :], outv[:, None], mask=cmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        D = x.shape[self.input_size]
        rows = x.numel() // D
        out = torch.empty_like(x)
        rank = torch.empty(rows, D, dtype=torch.int32, device=x.device)
        BR = 16
        BC = 16
        grid1 = (triton.cdiv(rows, BR), triton.cdiv(D, BC))
        _rank_kernel[grid1](x, rank, D, BR, BLOCK_C=BC)
        _out_kernel[(triton.cdiv(rows, BR),)](rank, out, D, BR, BLOCK_C=BC)
        return out.view(shape)
