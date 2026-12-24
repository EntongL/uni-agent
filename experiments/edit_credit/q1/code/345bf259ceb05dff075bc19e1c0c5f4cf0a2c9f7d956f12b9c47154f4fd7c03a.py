import torch
import triton
import triton.language as tl


@triton.jit
def _rank_kernel(X, RANK, D, BR, BLOCK_C: tl.constexpr):
    # rank stored row-major, row length BR: local rank of the BR rows in this block
    r0 = tl.program_id(0) * BR
    c0 = tl.program_id(1) * BLOCK_C
    ri = r0 + tl.arange(0, BR)
    ci = c0 + tl.arange(0, BLOCK_C)
    xj = tl.load(X + ri[:, None] * D + ci[None, :])   # [BR, BC]  value of row j at col c
    xi = tl.load(X + ri[None, :] * D + ci[:, None])   # [BC, BR]  value of row i at col c
    lt = xj < xi
    eq = xj == xi
    ktj = ci[:, None] < ci[None, :]
    m = lt | (eq & ktj)
    tl.store(RANK + (r0 + tl.arange(0, BR))[:, None] * BR + ci[None, :], m.to(tl.int32))


@triton.jit
def _out_kernel(RANK, OUT, D, BR, BLOCK_C: tl.constexpr):
    r0 = tl.program_id(0) * BR
    ci = tl.arange(0, BLOCK_C)
    ri = tl.arange(0, BR)
    rk = tl.load(RANK + (r0 + ri)[:, None] * BR + ci[None, :])
    cnt = tl.sum(tl.where(rk == 1, 1, 0), 1)          # [BR]
    sidx = tl.sum(tl.where(rk == 1, ci[None, :].to(tl.int32), 0), 1)
    outv = tl.sin((sidx - cnt + 1).to(tl.float32))    # [BR]
    tl.store(OUT + (r0 + ri)[:, None] * D + ci[None, :], outv[:, None])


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
        BR = 16
        rank = torch.empty(rows, BR, dtype=x.dtype, device=x.device)
        BC = 16
        grid1 = (triton.cdiv(rows, BR), triton.cdiv(D, BC))
        _rank_kernel[grid1](x, rank, D, BR, BLOCK_C=BC)
        _out_kernel[(triton.cdiv(rows, BR),)](rank, out, D, BR, BLOCK_C=triton.next_power_of_2(D))
        return out.view(shape)
