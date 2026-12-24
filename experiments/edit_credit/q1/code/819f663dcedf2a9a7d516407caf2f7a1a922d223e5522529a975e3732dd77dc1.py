import torch
import triton
import triton.language as tl


@triton.jit
def _triu_select_kernel(
    X_ptr, Cnt_ptr, OUT_ptr,
    M, N,
    RBLK, CBLK,
    R_TILE: tl.constexpr, C_TILE: tl.constexpr,
):
    """2D program grid: program (pr, pc) owns rows [pr*R_TILE, pr*R_TILE+R_TILE)
    and cols [pc*C_TILE, pc*C_TILE+C_TILE).

    For every (r, c) in the owned tile with c >= r (triu of ones_like mask),
    read x[r, c], reserve a slot with a masked atomic_add, store at OUT[slot].
    Within a tile, masked atomic_add fills the low indices in ascending c
    order; masked lanes are no-ops, so slot order is exactly row-major
    (r-major) -- matching torch.masked_select.
    """
    pr = tl.program_id(0)
    pc = tl.program_id(1)

    r0 = pr * R_TILE
    c0 = pc * C_TILE

    r = r0 + tl.arange(0, R_TILE)
    c = c0 + tl.arange(0, C_TILE)

    mask = (r <= c) & (c < N)
    val = tl.load(X_ptr + r[:, None] * N + c[None, :], mask=mask, other=0.0)
    slot = tl.atomic_add(Cnt_ptr, 1, mask=mask)
    tl.store(OUT_ptr + slot, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        dev = x.device
        if x.dim() == 2:
            M, N = x.shape
        else:
            M, N = x.numel(), 1
            x = x.reshape(M, N)

        # Exact upper-triangular element count (inclusive diagonal).
        total = M * N - M * (M - 1) // 2

        cnt = torch.zeros(1, dtype=torch.int32, device=dev)
        out = torch.empty(total, dtype=x.dtype, device=dev)

        C_TILE = max(1, triton.next_power_of_2(N))
        R_TILE = 4
        grid = (triton.cdiv(M, R_TILE), triton.cdiv(N, C_TILE))
        _triu_select_kernel[grid](x, cnt, out, M, N, R_TILE, C_TILE,
                                  R_TILE=R_TILE, C_TILE=C_TILE)
        return out
