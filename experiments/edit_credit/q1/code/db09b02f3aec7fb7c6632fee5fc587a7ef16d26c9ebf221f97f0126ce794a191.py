import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(x_ptr, out_ptr, p,
                        N, NCOLS,
                        BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    base = x_ptr + pid_n * N

    offs_m = tl.arange(0, BLOCK_M)
    row_active = offs_m < 1  # exactly one active row per program (BLOCK_M == 1)

    # ---- Pass 1: S = sum(|x|^p) over the row ----
    # |x|^p computed as exp(p*ln|x|); ln(0) = -inf -> exp(-inf) = 0.
    s = tl.zeros((BLOCK_M,), tl.float32)
    for c in range(0, NCOLS, BLOCK_N):
        offs = c + tl.arange(0, BLOCK_N)
        mask = row_active[:, None] & (offs[None, :] < N)
        v = tl.load(base + offs[None, :], mask=mask, other=0.0).to(tl.float32)
        av = tl.abs(v)
        ln = tl.log(av)
        ln = tl.where(av > 0, ln, float('-inf'))
        powp = tl.exp(p * ln)
        powp = tl.where(mask, powp, 0.0)
        s += tl.sum(powp, axis=1)

    # normalization constant C = S**(1/p) = exp(ln(S)/p)
    S = tl.where(s > 0, s, 1.0)
    lnS = tl.log(S)
    C = tl.exp(lnS / p)
    C = tl.where(s > 0, C, 1.0)

    # ---- Pass 2: normalized value in-register, track per-row argmin ----
    # All reductions are along axis 1 (the column/element axis).
    best_val = tl.full((BLOCK_M,), float('inf'), tl.float32)
    best_idx = tl.zeros((BLOCK_M,), tl.int32)
    for c in range(0, NCOLS, BLOCK_N):
        offs = c + tl.arange(0, BLOCK_N)
        mask = row_active[:, None] & (offs[None, :] < N)
        v = tl.load(base + offs[None, :], mask=mask, other=0.0).to(tl.float32)
        av = tl.abs(v)
        xnorm = tl.where(av > 0, av / C[:, None], 0.0)
        xnorm = tl.where(v < 0, -xnorm, xnorm)
        xnorm = tl.where(mask, xnorm, float('inf'))
        lt = xnorm < best_val[:, None]
        any_lt = tl.max(lt.to(tl.int32), axis=1)
        new_min = tl.min(xnorm, axis=1)
        new_idx = tl.min(tl.where(lt, offs[None, :], N)[None, :], axis=1)
        best_val = tl.where(any_lt > 0, new_min, best_val)
        best_idx = tl.where(any_lt > 0, new_idx, best_idx)

    tl.store(out_ptr + pid_n, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), dtype=torch.int64, device=x.device)

        BLOCK_M = 1
        if N <= 128:
            BLOCK_N = N
        elif N <= 256:
            BLOCK_N = 128
        else:
            BLOCK_N = 64
        NCOLS = triton.cdiv(N, BLOCK_N)

        grid = (B,)
        _norm_argmin_kernel[grid](x, out, self.p, N, NCOLS,
                                  BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
