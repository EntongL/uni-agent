import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(x_ptr, out_ptr, p, N,
                        BLOCK_N: tl.constexpr):
    # One program per row. Scalar loop-carried reduction state (best_val,
    # best_idx) updated with tl.minimum / tl.where; no 1-D vs 2-D shape mixing.
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)

    # ---- Pass 1: S = sum(|x|^p) over the row. |x|^p = exp(p*ln|x|); ln(0)=-inf -> 0.
    s = 0.0
    for c in range(0, N, BLOCK_N):
        offs = c + offs_n
        v = tl.load(x_ptr + r * N + offs, mask=offs < N, other=0.0).to(tl.float32)
        av = tl.abs(v)
        ln = tl.log(av)
        ln = tl.where(av > 0, ln, float('-inf'))
        pp = tl.exp(p * ln)
        pp = tl.where(offs < N, pp, 0.0)
        s += tl.sum(pp)

    # ---- normalization constant C = S**(1/p) = exp(ln(S)/p) ----
    C = tl.exp(tl.log(s) / p)
    C = tl.where(s > 0, C, 1.0)

    # ---- Pass 2: normalized value in-register, first-min (torch.argmin) ----
    best_val = float('inf')
    best_idx = N
    for c in range(0, N, BLOCK_N):
        offs = c + offs_n
        v = tl.load(x_ptr + r * N + offs, mask=offs < N, other=0.0).to(tl.float32)
        av = tl.abs(v)
        xn = tl.where(av > 0, av / C, 0.0)
        xn = tl.where(v < 0, -xn, xn)
        xn = tl.where(offs < N, xn, float('inf'))
        lt = xn < best_val
        new_min = tl.min(xn)
        new_idx = tl.min(tl.where(lt, offs, N))
        best_val = tl.minimum(best_val, new_min)
        best_idx = tl.where(best_val < new_min, best_idx, new_idx)

    tl.store(out_ptr + r, best_idx)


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
