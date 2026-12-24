import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(
    X, OUT,
    M, N,
    BLOCK_M: tl.constexpr,
):
    # One program per column (j). Computes inclusive cumsum of cos(x) along dim 0.
    j = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    # Load column j: element (i, j) is at X[i * N + j]
    x = tl.load(X + offs * N + j, mask=mask, other=0.0)
    cv = tl.cos(x)  # shape [BLOCK_M]

    # Inclusive prefix sum along the M axis via comparison matrix.
    row = offs[:, None]
    col = offs[None, :]
    cmask = (row >= col) & (mask[None, :])
    sel = tl.where(cmask, cv[None, :], 0.0)  # [BLOCK_M, BLOCK_M]
    out = tl.sum(sel, axis=1)  # [BLOCK_M]

    tl.store(OUT + offs * N + j, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1] if x.dim() > 1 else 1
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        _cos_cumsum_kernel[(N,)](
            x, out, M, N,
            BLOCK_M=BLOCK_M,
        )
        return out
