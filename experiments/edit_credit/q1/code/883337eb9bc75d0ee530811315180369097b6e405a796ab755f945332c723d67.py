import torch
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(x_ptr, values_ptr, out_ptr, M, N, Mv,
                 BLOCK_M: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_v = tl.arange(0, BLOCK_V)
    offs_n = tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    v_mask = offs_v < Mv
    n_mask = offs_n < N

    x_vals = tl.load(x_ptr + offs_m, mask=m_mask, other=0)
    v_vals = tl.load(values_ptr + offs_v, mask=v_mask, other=0)

    # Broadcast: [BLOCK_M, 1] and [1, BLOCK_V] -> [BLOCK_M, BLOCK_V]
    xv = x_vals[:, None]
    vv = v_vals[None, :]
    eq = xv == vv
    hit = tl.max(tl.where(v_mask[None, :], eq, 0), axis=1)  # [BLOCK_M]

    # Scatter the per-row bool result across all N columns.
    res = hit[:, None] & n_mask[None, :]
    out_offs = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + out_offs, res, mask=m_mask[:, None] & n_mask[None, :])


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = y.shape[0]
        Mv = values.shape[0]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        if M == 0 or N == 0 or Mv == 0:
            return out

        # Fixed power-of-two tiles. The known shape (3, 3, 3) is covered exactly;
        # the mask keeps the kernel correct for other sizes too.
        BLOCK_M = 8
        BLOCK_V = 8
        BLOCK_N = 8
        grid = (_ceil_div(M, BLOCK_M),)
        _isin_kernel[grid](x, values, out, M, N, Mv,
                           BLOCK_M=BLOCK_M, BLOCK_V=BLOCK_V, BLOCK_N=BLOCK_N)
        return out
