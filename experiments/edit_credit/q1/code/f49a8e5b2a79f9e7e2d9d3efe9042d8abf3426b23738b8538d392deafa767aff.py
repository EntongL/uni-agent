import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(x_ptr, out_ptr, p, N,
                        BLOCK_N: tl.constexpr):
    # One program per row; vectorized 2-D tile over columns (rows x cols).
    # Loop-carried scalars (best_val/best_idx) are kept 1-D via axis-1 reductions,
    # which is the Triton-3.2-safe reduction idiom.
    r = tl.program_id(0)
    offs_m = tl.arange(0, 1)
    active = offs_m < 1  # one active row per program
    offs_n = tl.arange(0, BLOCK_N)

    # ---- Pass 1: S = sum(|x|^p) over the row. |x|^p = exp(p*ln|x|); ln(0)=-inf -> 0.
    s = tl.zeros((1,), tl.float32)
    for c in range(0, N, BLOCK_N):
        v = tl.load(x_ptr + r * N + (c + offs_n)[None, :],
                    mask=active[:, None] & ((c + offs_n)[None, :] < N), other=0.0).to(tl.float32)
        av = tl.abs(v)
        ln = tl.log(av)
        ln = tl.where(av > 0, ln, float('-inf'))
        pp = tl.exp(p * ln)
        pp = tl.where(active[:, None] & ((c + offs_n)[None, :] < N), pp, 0.0)
        s += tl.sum(pp, axis=1)

    # ---- normalization constant C = S**(1/p) = exp(ln(S)/p) ----
    S = tl.where(s > 0, s, 1.0)
    C = tl.exp(tl.log(S) / p)
    C = tl.where(s > 0, C, 1.0)

    # ---- Pass 2: normalized value in-register, first-min (torch.argmin) ----
    best_val = tl.full((1,), float('inf'), tl.float32)
    best_idx = tl.zeros((1,), tl.int32)
    for c in range(0, N, BLOCK_N):
        v = tl.load(x_ptr + r * N + (c + offs_n)[None, :],
                    mask=active[:, None] & ((c + offs_n)[None, :] < N), other=0.0).to(tl.float32)
        av = tl.abs(v)
        xn = tl.where(av > 0, av / C[:, None], 0.0)
        xn = tl.where(v < 0, -xn, xn)
        xn = tl.where(active[:, None] & ((c + offs_n)[None, :] < N), xn, float('inf'))
        lt = xn < best_val[:, None]
        any_lt = tl.max(lt.to(tl.int32), axis=1)
        new_min = tl.min(xn, axis=1)
        new_idx = tl.min(tl.where(lt, (c + offs_n)[None, :], N)[None, :], axis=1)
        best_val = tl.where(any_lt > 0, new_min, best_val)
        best_idx = tl.where(any_lt > 0, new_idx, best_idx)

    tl.store(out_ptr + r, tl.min(best_idx, axis=0))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), dtype=torch.int64, device=x.device)
        if N <= 128:
            BLOCK_N = triton.next_power_of_2(N)
        else:
            BLOCK_N = 128
        _norm_argmin_kernel[(B,)](x, out, self.p, N, BLOCK_N=BLOCK_N)
        return out
