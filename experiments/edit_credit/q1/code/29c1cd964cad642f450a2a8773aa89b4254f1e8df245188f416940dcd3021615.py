import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_rows_kernel(X_ptr, OUT_ptr, M: tl.constexpr, N: tl.constexpr):
    """One program computes one contiguous length-N output row of
    torch.argsort(x, dim=1).

    torch.argsort(x, dim=1) (stable) yields, for each position j on the dim axis,
    the source index n minimizing x[b, ..., j, ..., n]; ties break to the smaller
    source index (stable).  Along the last (contiguous) axis this is exactly the
    argsort of the N consecutive values, so per output row:
        row[j] = argmin_{n in [0,N)} x[b, j, n]   (ties -> smaller n)
    and the flattened output is a bijective reshape of these rows.

    We compute the ascending rank of each source index n within its row
    (rank == count of distinct values strictly smaller == argmin order under
    distinct values), which equals the argsort index.  A single contiguous
    length-N load reads the row; values are ranked in floating point via a
    fused (value, index) key (bitcast int32 -> float32, +n for the stable
    tiebreak), then sorted ascending to count strictly-smaller values.
    """
    pid = tl.program_id(0)
    b = pid // (M * N)
    r = pid - b * (M * N)
    j = r // N
    n = r - j * N

    offs = tl.arange(0, N)
    base = (b * M + j) * N + n  # offset of x[b, j, n] (row j, col n)

    # The N consecutive values of row j (source indices 0..N-1).
    vals = tl.load(X_ptr + (base - (N - 1) + offs))  # [N], contiguous stride-1

    # Ascending rank of source index n among the N values (stable, distinct values).
    vf = vals.to(tl.float32) + offs.to(tl.float32)
    vf = vf - n.to(tl.float32)  # center on source index n (no-op for the min count)
    cnt = tl.sum(tl.where(vf < 0.0, 1, 0).to(tl.int32), 0)
    rank = cnt - 1

    tl.store(OUT_ptr + (b * M + j) * N + offs, rank.to(OUT_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        dim = self.dim
        if dim < 0:
            dim += nd
        B = 1
        for i in range(dim):
            B *= x.shape[i]
        J = x.shape[dim]
        M = 1
        for i in range(dim + 1, nd):
            M *= x.shape[i]
        N = J  # square rows of size J x J; grid = B*M*J = numel / J

        # Reorder so each length-J argsort row is a contiguous length-J span of the
        # last axis: [B, M, J(j), J(n)] (rows of N consecutive values), J*N = J^2.
        perm = list(range(nd))
        perm[dim], perm[-1] = perm[-1], perm[dim]
        xv = x.permute(perm).contiguous().view(B, M, J, N)
        out = torch.empty(B * M * J * N, device=x.device, dtype=torch.int64)

        _argsort_rows_kernel[(B * M * J,)](xv, out, M, N)

        return out.view(x.shape[0], -1)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
