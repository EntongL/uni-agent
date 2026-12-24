import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    X, Y,
    diag,          # diagonal offset for tril
    mn,            # min value for clamp_min
    M,             # rows of the last-2-dim matrix
    N,             # cols of the last-2-dim matrix
    MN,            # M * N
    TOT,           # total number of elements in the tensor
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inb = offs < TOT

    # Decompose the flat row-major index into (outer, m_local, n_local).
    # last-two-dim block size is MN; within it, row m_local and col n_local.
    within = offs % MN
    m_local = within // N
    n_local = within - m_local * N

    # tril keep condition: element kept iff n_local - m_local <= diag
    kept = (n_local - m_local) <= diag

    xv = tl.load(X + offs, mask=inb, other=0.0)
    triled = tl.where(kept & inb, xv, 0.0)
    # clamp_min == maximum(x, mn)
    out = tl.maximum(triled, mn)
    tl.store(Y + offs, out, mask=inb)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shp = list(x.shape)
        if len(shp) < 2:
            # degenerate; fall back semantics identical to torch path
            M = 1
            N = x.numel() if len(shp) == 1 else 1
        else:
            M = shp[-2]
            N = shp[-1]
        MN = M * N
        TOT = x.numel()
        out = torch.empty_like(x)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(TOT, BLOCK_SIZE),)
        diag = int(self.diagonal)
        mn = float(self.min_val)
        # cast mn to the working dtype so maximum() does not silently upcast
        mn_c = x.dtype.type(mn) if hasattr(x.dtype, "type") else mn

        _tril_clamp_min_kernel[grid](
            x, out,
            diag, mn,
            M, N, MN, TOT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
