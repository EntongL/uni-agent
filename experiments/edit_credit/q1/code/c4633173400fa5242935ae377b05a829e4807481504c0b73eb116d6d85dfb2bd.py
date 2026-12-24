import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr,
                    C, N,
                    BLOCK_SIZE: tl.constexpr):
    """
    x has shape (B, C, N). Reference: erf(x) then torch.any(x, dim=1).
    dim=1 is the middle (C) axis, so out has shape (B, N) and
    out[b, n] = OR over c of (erf(x[b, c, n]) != 0).

    torch.any on a float tensor tests `!= 0` (not `> 0`).  Because |a| == 0 is
    equivalent to a == 0 (and handles -0.0 correctly), this is OR of (|erf| > 0).

    Each program handles one (b, n) output element and loops over the C axis.
    The C elements for a fixed (b, n) are strided by N in memory.
    """
    b = tl.program_id(0)
    n = tl.program_id(1)

    acc = tl.zeros((), dtype=tl.int32)

    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, C, BLOCK_SIZE):
        idx = start + offs
        mask = idx < C
        # element (b, c, n) lives at ((b * C + c) * N + n)
        addr = (b * C + idx) * N + n
        x = tl.load(x_ptr + addr, mask=mask, other=0.0)
        e = tl.erf(x)
        # float any semantics: nonzero == (|e| > 0), robust to -0.0
        pos = (tl.abs(e) > 0.0).to(tl.int32)
        acc = acc + tl.sum(pos, 0)

    result = (acc > 0).to(tl.int8)
    tl.store(out_ptr + b * N + n, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, N = x.shape

        BLOCK_SIZE = triton.next_power_of_2(C)
        out = torch.empty((B, N), dtype=torch.bool, device=x.device)

        grid = (B, N)
        _erf_any_kernel[grid](x, out, C, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
