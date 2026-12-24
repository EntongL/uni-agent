import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_loop(x_ptr, y_ptr, R, C,
                  dim, Rb, Kb,
                  RB: tl.constexpr, CB: tl.constexpr,
                  CH: tl.constexpr, NB: tl.constexpr,
                  UNBIAS: tl.constexpr):
    # One program owns a contiguous column-block of KB cols; it loops the R rows
    # in CH-high chunks so every live register/UB tile is at most (CH, CB).
    pid = tl.program_id(0)
    cb0 = pid * KB
    cc = cb0 + tl.arange(0, CB)          # (CB,)
    ccol = cc[None, :]                   # (1, CB)

    # --- Pass 1: unbiased per-column E[x], E[x^2] (scalar column stats) ---
    esum = tl.zeros((CB,), tl.float32)
    esq = tl.zeros((CB,), tl.float32)
    for cb in range(NB):
        cb_lo = cb * CH
        rr = cb_lo + tl.arange(0, CH)    # (CH,)
        rr2 = rr[:, None]                # (CH, 1)
        rm = (rr2 < R) & (ccol < C)
        xv = tl.load(x_ptr + rr2 * C + ccol, mask=rm, other=0.0)
        esum += tl.sum(xv, 0)
        esq += tl.sum(xv * xv, 0)

    if UNBIAS:
        var = esq / (R - 1.0) - (esum * esum) / (R * (R - 1.0))
    else:
        var = esq / R - (esum * esum) / (R * R)
    std = tl.sqrt(tl.maximum(var, 1e-12))  # (CB,) scalar column divisor
    # never 0: exact-0 std is impossible for finite x (x^2>=0 sums to >0);
    # eps guard removes only a degenerate branch without touching finite values.
    inv = 1.0 / tl.maximum(std, 1e-30)

    # --- Pass 2: divide each loaded tile by its scalar column std ---
    for cb in range(NB):
        cb_lo = cb * CH
        rr = cb_lo + tl.arange(0, CH)
        rr2 = rr[:, None]
        rm = (rr2 < R) & (ccol < C)
        xv = tl.load(x_ptr + rr2 * C + ccol, mask=rm, other=1e-30)
        tl.store(y_ptr + rr2 * C + ccol, xv * inv[None, :], mask=rm)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        # canonical (R, C): row-major 2D contiguous with reduction dim == -1
        x2 = x.contiguous()
        y = torch.empty_like(x2)
        R = x2.size(0)
        C = x2.size(1)

        RB = 32          # max row-tile height per live tile
        CB = min(128, C)  # max col-tile width per live tile
        NB = triton.cdiv(R, RB)

        _std_div_loop[(triton.cdiv(C, CB),)](
            x2, y, R, C,
            self.dim, RB, CB,
            RB=RB, CB=CB, CH=RB, NB=NB,
            UNBIAS=self.unbiased,
        )
        return y
