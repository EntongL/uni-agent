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
    flattened (n, r, s) position along dim=1.  We load a 2-D tile of shape
    (ROWS_PER_BLOCK, CL) where tile[row, c] is channel c of that row; masked
    lanes (c >= C) carry -inf.  Along the channel axis we take the
    first-occurrence argmax (smallest index among ties, matching torch.argmax)
    via an integer min, then compute sinc(argmax) == sin(pi*i)/(pi*i) with
    sinc(0) == 1.
    """
    pid = tl.program_id(0)

    ridx = tl.arange(0, ROWS_PER_BLOCK)
    cidx = tl.arange(0, CL)
    row = pid * ROWS_PER_BLOCK + ridx
    rowm = row < NROWS

    s = row % S
    r = (row // S) % R
    n = row // (R * S)
    base = n * (R * S * C) + r * S + s  # (ROWS_PER_BLOCK,)

    ptr = base[:, None] + cidx[None, :] * (R * S)
    cmask = cidx < C
    mask = rowm[:, None] & cmask[None, :]
    vals = tl.load(X + ptr, mask=mask, other=-float("inf"))  # (ROWS, CL)

    best_val = tl.max(vals, 1)  # (ROWS,)
    is_eq = (vals == best_val[:, None]) & cmask[None, :]  # (ROWS, CL)
    # first-occurrence argmax: smallest cidx among is_eq lanes
    BIG = 1 << 30
    cand = tl.where(is_eq, cidx[None, :], BIG)
    best_idx = tl.min(cand, 1)  # (ROWS,)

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
