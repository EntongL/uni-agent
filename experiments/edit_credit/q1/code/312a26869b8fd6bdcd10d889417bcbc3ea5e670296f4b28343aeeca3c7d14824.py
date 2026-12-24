import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    batch = tl.program_id(0)
    # Each program handles one batch element
    # Compute erf over the (N, M) slice, then any along dim=1
    # Result is a vector of size N
    n_start = tl.program_id(1) * BLOCK_N
    # Load the (BLOCK_N, M) tile and compute erf, then any along M
    # We process M in chunks of BLOCK_M
    result = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for m_start in range(0, M, BLOCK_M):
        cols = m_start + tl.arange(0, BLOCK_M)
        rows = n_start + tl.arange(0, BLOCK_N)
        # Load tile
        tile = tl.load(x_ptr + (batch * N + rows)[:, None] * M + cols[None, :],
                       mask=(rows < N)[:, None] & (cols < M)[None, :],
                       other=0.0)
        # Compute erf: erf(x) = 2/sqrt(pi) * integral... use approximation
        # erf(x) ≈ sign(x) * exp(-x^2 + (2/sqrt(pi))*x*(c1*t + c2*t^2 + ...)) where t = 1/(1+e*x)
        # Simpler: use the fact that for |x| > ~6, erf ≈ sign(x)
        # Use a polynomial approximation
        abs_x = tl.abs(tile)
        sign_x = tl.where(tile >= 0, 1.0, -1.0)
        # Winitzki-like or A&S approximation
        # erf(x) ≈ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x)
        # where t = 1/(1 + p*x), p = 0.3275911
        # This is the Abramowitz and Stegun formula
        p = 0.3275911
        t = 1.0 / (1.0 + p * abs_x)
        t2 = t * t
        # Polynomial: 1 - ((((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t) * exp(-x^2)
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        poly = a1 * t + a2 * t2 + a3 * t2 * t + a4 * t2 * t2 + a5 * t2 * t2 * t
        erf_val = sign_x * (1.0 - poly * tl.exp(-tile * tile))
        # any along M: check if any erf_val != 0
        # erf(x) == 0 only when x == 0
        # So any(erf(x) != 0) along M is equivalent to any(x != 0) along M
        # But we need to be exact: erf(x) = 0 iff x = 0
        nonzero = tl.abs(erf_val) > 0.0
        result = result | tl.max(tl.where(nonzero, 1, 0), axis=1)

    # Store result
    rows = n_start + tl.arange(0, BLOCK_N)
    tl.store(out_ptr + batch * N + rows, result, mask=rows < N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        N = shape[1]
        M = shape[2]
        out = torch.empty((shape[0], N), dtype=torch.bool, device=x.device)

        BLOCK_N = 16
        BLOCK_M = 128

        grid = (shape[0], tl.cdiv(N, BLOCK_N))
        _erf_any_kernel[grid](x, out, N, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)

        return out
