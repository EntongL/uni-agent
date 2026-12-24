import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(
    X, OUT,
    M, N,
    BR: tl.constexpr, BC: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r0 = pid_r * BR
    c0 = pid_c * BC
    offs_r = r0 + tl.arange(0, BR)
    offs_c = c0 + tl.arange(0, BC)

    mr = offs_r < M
    mc = offs_c < N
    triu = (offs_c[None, :] >= offs_r[:, None]) & mc[None, :] & mr[:, None]

    val = tl.load(X + offs_r[:, None] * N + offs_c[None, :], mask=triu, other=0.0)

    # exclusive per-row prefix of cnt[i] = max(0, N - i), closed form:
    #   start[r] = m*N - m*(m-1)//2   where m = min(r, N)
    m = tl.where(offs_r < N, offs_r, N)
    start = m * N - m * (m - 1) // 2
    # within row r the selected columns are c in [r, N); local index is (c - r)
    out_idx = start[:, None] + (offs_c[None, :] - offs_r[:, None])
    tl.store(OUT + out_idx, val, mask=triu)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape

        # packed 1-D triu gather size = sum_r max(0, N - r)
        if M <= N:
            out_n = M * N - M * (M - 1) // 2
        else:
            out_n = N * (N + 1) // 2

        out = torch.empty(out_n, device=x.device, dtype=x.dtype)

        BR = 16
        BC = 16
        grid_r = (M + BR - 1) // BR
        grid_c = (N + BC - 1) // BC
        _triu_masked_select_kernel[(grid_r, grid_c)](
            x, out, M, N,
            BR=BR, BC=BC,
        )
        return out
