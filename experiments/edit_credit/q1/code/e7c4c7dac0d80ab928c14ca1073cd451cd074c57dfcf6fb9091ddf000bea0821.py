import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N,
                               M1i, M2i, M4i,
                               OUT_TOTAL, BLOCK_SIZE: tl.constexpr):
    """
    Reference semantics:
        mask = torch.triu(torch.ones_like(x)) == 1   # upper triangle incl. diagonal
        output = torch.masked_select(x, mask)         # 1D flat, row-major

    For a (M, N) row-major matrix, upper-triangular entries (i <= j) appear in
    row-major order.  Element (i, j) has row-major flat index src = i*N + j and
    compact destination index:
        out_pos = i*(2*N - i - 1)//2 + (j - i)
    We iterate i over the tile, compute j = i + (pos - base), and store x[i, j].
    """
    pid = tl.program_id(0)
    pos = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    pos_ok = pos < OUT_TOTAL

    base = pos * M1i + M2i
    i = (base * M4i) // (2 * N)

    rem = pos - (i * (2 * N - i - 1)) * M2i
    j = i + rem
    src = i * N + j

    valid = pos_ok & (i < M) & (j < N)
    val = tl.load(x_ptr + src, mask=valid)
    tl.store(out_ptr + pos, val, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        x2 = x.view(-1)
        M = x2.size(0)
        N = x2.size(1)
        OUT_TOTAL = M * (2 * N - M + 1) // 2
        out = torch.empty((OUT_TOTAL,), device=x.device, dtype=x.dtype)

        M1i = (2 * N - M + 1) // 2
        M2i = M1i // 2
        M4i = M1i // 4

        BLOCK_SIZE = 128
        grid = (triton.cdiv(OUT_TOTAL, BLOCK_SIZE),)
        _triu_masked_select_kernel[grid](
            x, out, M, N, M1i, M2i, M4i, OUT_TOTAL, BLOCK_SIZE=BLOCK_SIZE)
        return out
