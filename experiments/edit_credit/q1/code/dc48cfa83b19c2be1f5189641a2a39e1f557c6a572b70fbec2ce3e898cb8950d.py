import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr,
    y_ptr,
    values_ptr,
    out_ptr,
    M,
    N,
    V,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_v = tl.program_id(2)

    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    v0 = pid_v * BLOCK_V

    m_offs = m0 + tl.arange(0, BLOCK_M)
    n_offs = n0 + tl.arange(0, BLOCK_N)
    v_offs = v0 + tl.arange(0, BLOCK_V)

    m_mask = m_offs < M
    n_mask = n_offs < N
    v_mask = v_offs < V

    xv = tl.load(x_ptr + m_offs, mask=m_mask, other=0)
    vals = tl.load(values_ptr + v_offs, mask=v_mask, other=0)

    match = (xv[:, None] == vals[None, :])
    found = tl.max(tl.where(match, 1, 0), axis=1)  # [BLOCK_M]

    # out is [M, N]; element (m, n) = found[m]. Broadcast along N.
    out_ptrs = out_ptr + m_offs[:, None] * N + n_offs[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, found[:, None], mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        M = x.numel()
        N = y.numel()
        V = values.numel()

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_V = 128

        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
            triton.cdiv(V, BLOCK_V),
        )
        _meshgrid_isin_kernel[grid](
            x, y, values, out, M, N, V,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_V=BLOCK_V,
        )
        return out
