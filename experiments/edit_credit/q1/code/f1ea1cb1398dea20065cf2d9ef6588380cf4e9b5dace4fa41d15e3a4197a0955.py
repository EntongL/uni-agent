import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(
    X,
    Y,
    N,          # dim=1 size (reduction)
    M,          # dim=2 size (kept)
    RBLK: tl.constexpr,
    CBLK: tl.constexpr,
):
    row = tl.program_id(0)
    cbase = tl.program_id(1) * CBLK

    rows = tl.arange(0, RBLK)
    cols = tl.arange(0, CBLK)
    rm = rows[:, None] < M
    cm = cols[None, :] < M
    mask2d = rm & cm

    base = row * N * M + cbase
    acc = tl.zeros((RBLK, CBLK), dtype=tl.int32)
    for n in tl.range(0, N):
        offs = base + n * M + rows[:, None] * M + cols[None, :]
        vals = tl.load(X + offs, mask=mask2d, other=0.0)
        e = tl.math.erf(vals)
        nz = (e != 0.0).to(tl.int32)
        acc = acc + nz

    result = (acc > 0).to(tl.int8)
    offs_y = row * M + rows[:, None] * M + cols[None, :]
    tl.store(Y + offs_y, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N, M = x.shape[0], x.shape[1], x.shape[2]

        RBLK = 16
        CBLK = 64

        y = torch.empty((B, M), device=x.device, dtype=torch.bool)
        grid = (B, triton.cdiv(M, CBLK))
        _erf_any_kernel[grid](x, y, N, M, RBLK=RBLK, CBLK=CBLK)
        return y
