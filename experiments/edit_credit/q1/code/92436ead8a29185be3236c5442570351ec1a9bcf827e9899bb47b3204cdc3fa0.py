import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Out,
                        R, S, C,
                        NROWS,
                        ROWS_PER_BLOCK: tl.constexpr,
                        CL: tl.constexpr):
    """
    Fused argmax(dim=1) + sinc over an N x C x R x S contiguous fp32 tensor.

    Each program owns ROWS_PER_BLOCK rows of the output, where a "row" is one
    flattened (n, r, s) position along dim=1.  For every owned row we gather the
    C channel values (C <= CL, masked) and take the first-occurrence argmax
    (strict '>' keeps the earliest index, matching torch.argmax), then compute
    sinc(argmax) == sin(pi*i)/(pi*i) with sinc(0) == 1.
    """
    pid = tl.program_id(0)

    row = pid * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    rowm = row < NROWS

    s = row % S
    r = (row // S) % R
    n = row // (R * S)

    base = X + (n * R * S * C + r * S + s)

    lane = tl.arange(0, CL)
    cmask = lane < C
    vals = tl.load(base + lane * (R * S), mask=cmask, other=-float("inf"))

    best_val = tl.max(vals, 0)
    # first-occurrence argmax: smallest lane index holding the max
    is_max = vals == best_val
    first_mask = tl.cumsum(is_max, 0) == 1
    best_idx = tl.sum(tl.where(first_mask, lane, 0), 0)

    best_f = tl.cast(best_idx, tl.float32)
    pi = tl.constexpr(3.14159265358979323846)
    arg = pi * best_f
    num = tl.sin(arg)
    outv = tl.where(best_f == 0.0, 1.0, num / arg)
    tl.store(Out + row, outv, mask=rowm)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, R, S = x.shape
        out = torch.empty((N, R, S), dtype=torch.float32, device=x.device)
        NROWS = N * R * S

        ROWS_PER_BLOCK = 32
        CL = max(triton.next_power_of_2(int(C)), 2)

        grid = (triton.cdiv(NROWS, ROWS_PER_BLOCK),)
        _argmax_sinc_kernel[grid](
            x, out, R, S, C, NROWS,
            ROWS_PER_BLOCK=ROWS_PER_BLOCK,
            CL=CL,
        )
        return out
