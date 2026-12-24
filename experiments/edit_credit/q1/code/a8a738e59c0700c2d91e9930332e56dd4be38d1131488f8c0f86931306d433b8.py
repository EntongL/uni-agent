import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(
    X, OUT,
    M, N, OUT_N,
    BR: tl.constexpr, BC: tl.constexpr,
):
    pid = tl.program_id(0)
    r0 = pid * BR
    offs_r = r0 + tl.arange(0, BR)
    offs_c = tl.arange(0, BC)

    mr = offs_r < M
    mc = offs_c < N
    triu = (offs_c[None, :] >= offs_r[:, None]) & mc[None, :] & mr[:, None]

    val = tl.load(X + offs_r[:, None] * N + offs_c[None, :], mask=triu, other=0.0)

    base = offs_r * N - offs_r * (offs_r + 1) // 2
    out_idx = base[:, None] + offs_c[None, :]
    sm = triu & (out_idx < OUT_N)
    tl.store(OUT + out_idx, val, mask=sm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out_n = M * (N + 1) // 2
        out = torch.empty(out_n, device=x.device, dtype=x.dtype)

        BC = N
        while BC > 128 and (BC % 2 == 0):
            BC //= 2
        BR = max(1, 256 // BC)

        nprog = (M + BR - 1) // BR
        grid = (nprog,)
        _triu_masked_select_kernel[grid](
            x, out, M, N, out_n,
            BR=BR, BC=BC,
        )
        return out
