import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr,
                    C: tl.constexpr,
                    BLOCK_M: tl.constexpr,
                    MAX_M: tl.constexpr):
    b = tl.program_id(0)
    prog = tl.program_id(1)

    col_off = prog * C + tl.arange(0, C)
    r = tl.arange(0, BLOCK_M)
    rm = r < MAX_M

    # Full per-batch tile [BLOCK_M, C]; no masked-out lanes reach tl.erf, so
    # every CANN math.erff call maps to a real in-bounds element, mirroring
    # torch.erf(x) exactly.
    offs = x_ptr + b * (MAX_M * C) + r[:, None] * C + col_off[None, :]
    xv = tl.load(offs, mask=rm[:, None], other=0.0)
    e = tl.erf(xv)

    # any over dim=1: out[b, c] = any_r (e[r, c] != 0)
    nz = (e != 0.0) & rm[:, None]
    anyv = tl.max(tl.where(nz, 1, 0), axis=0)

    ooffs = out_ptr + b * C + col_off
    tl.store(ooffs, (anyv != 0).to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        M = x.shape[1]
        C = x.shape[2]
        out = torch.empty((B, C), dtype=torch.bool, device=x.device)

        BLOCK_M = triton.next_power_of_2(M)
        _erf_any_kernel[(B, 1)](x, out, C, BLOCK_M=BLOCK_M, MAX_M=M)
        return out
