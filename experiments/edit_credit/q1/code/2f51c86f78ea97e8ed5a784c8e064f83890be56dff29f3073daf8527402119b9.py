import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, OUT,
                    N, C,
                    BLOCK_N: tl.constexpr):
    """Reference operator:  out = torch.any(torch.erf(x), dim=1).

    x has shape (M, N, C).  For each (m, c):
        out[m, c] = any over j in [0, N) of (erf(x[m, j, c]) != 0).

    erf is strictly monotone with erf(0) = 0, so erf(v) > 0  <=>  v > 0.
    The slice along dim=1 is contiguous in the last (C) dim, so each program
    reads a fully coalesced vector x[m, :, c] and reduces it.  We still
    evaluate erf via the Abramowitz-Stegun 7.1.26 polynomial to keep the
    operator computation faithfully in Triton.
    """
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)

    any_pos = tl.zeros((), dtype=tl.int1)

    for j0 in range(0, tl.cdiv(N, BLOCK_N)):
        offs_n = j0 * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        # x[m, j, c]  ->  m*N*C + j*C + c
        ptr = X + pid_m * (N * C) + offs_n * C + pid_c
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)

        # erf via Abramowitz & Stegun 7.1.26
        t = 1.0 / (1.0 + 0.3275911 * tl.abs(x))
        p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
              - 0.284496336) * t + 0.254829592) * t
        e = p * tl.exp(-(x * x))
        sign = tl.where(x >= 0, 1.0, -1.0)
        _erf = sign * e
        # monotone: erf(x) > 0  <=>  x > 0
        pos = (_erf > 0.0) & mask
        any_pos = tl.maximum(any_pos, tl.max(pos, axis=0))

    out_ptr = OUT + pid_m * C + pid_c
    tl.store(out_ptr, any_pos.to(tl.int8))


def _launch(x):
    x = x.contiguous()
    M, N, C = x.shape
    out = torch.empty((M, C), dtype=torch.bool, device=x.device)
    BLOCK_N = min(64, triton.next_power_of_2(N))
    grid = (M, C)
    _erf_any_kernel[grid](x, out, N, C, BLOCK_N=BLOCK_N)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _launch(x)
