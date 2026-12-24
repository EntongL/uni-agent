import torch
import triton
import triton.language as tl


@triton.jit
def _triu_select_kernel(
    X_ptr, Cnt_ptr, OUT_ptr,
    M, N,
    TILE: tl.constexpr,
):
    """Row-block kernel. Each program owns one row block [r0, r1).

    For every (r, c) in the block with c >= r (triu of ones_like mask),
    it reads x[r, c], atomically reserves a slot in Cnt_ptr, and stores the
    value at OUT[slot].  The slot order matches torch.masked_select's
    row-major (r-major) ordering exactly.
    """
    r0 = tl.program_id(0)
    c = tl.arange(0, N)
    for r in range(r0, r0 + TILE):
        mask = (r <= c) & (c < N)
        val = tl.load(X_ptr + r * N + c, mask=mask)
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

        # Exact upper-triangular element count (inclusive diagonal): M*N - M*(M-1)/2
        total = M * N - M * (M - 1) // 2

        cnt = torch.zeros(1, dtype=torch.int32, device=dev)
        out = torch.empty(total, dtype=x.dtype, device=dev)

        TILE = 8
        grid = (triton.cdiv(M, TILE),)
        _triu_select_kernel[grid](x, cnt, out, M, N, TILE=TILE)
        return out
