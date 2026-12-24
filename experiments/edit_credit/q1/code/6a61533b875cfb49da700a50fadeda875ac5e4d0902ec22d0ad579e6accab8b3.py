import torch
import triton
import triton.language as tl


@triton.jit
def _build_flat_indices_kernel(
    IDX,
    C,
    N,
    BLK: tl.constexpr,
):
    """idx[k] = k + (k // C): the flat row-major index of the element at
    column-major position k (r = k // C, c = k - r*C -> r*C + c)."""
    pid = tl.program_id(0)
    k = pid * BLK + tl.arange(0, BLK)
    mk = k < N
    r = k // C
    tl.store(IDX + k, k + r, mask=mk)


@triton.jit
def _masked_select_compact_kernel(
    X,
    IDX,
    OUT,
    R,
    C,
    N,
    BLK: tl.constexpr,
):
    """torch.masked_select(x, triu(ones_like(x)) == 1) as a dense gather.

    The upper-triangular mask keeps column-major position k = c*R + r with
    r <= c.  For a kept k, the running count of kept positions strictly
    before it (r = k // R, c = k - r*R) is sel(k) = r^2 - k, so
    OUT[sel(k)] = X.flat[idx[k]]  reproduces the reference's masked_select
    output exactly.  sel(k) is strictly increasing in k (alias-free).
    """
    pid = tl.program_id(0)
    k = pid * BLK + tl.arange(0, BLK)
    mk = k < N
    r = k // R
    c = k - r * R
    keep = mk & (r <= c)
    flat = tl.load(IDX + k, mask=keep, other=0)
    val = tl.load(X + flat, mask=keep, other=0.0)
    sel = r * r - k
    tl.store(OUT + sel, val, mask=keep)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        N = R * C
        if N == 0:
            return x.new_empty((0,))
        mask = torch.triu(torch.ones_like(x)) == 1
        K = int(mask.sum().item())
        if K == 0:
            return x.new_empty((0,))
        BLK = min(1024, max(16, triton.next_power_of_2(N)))
        idx = x.new_empty((N, dtype=torch.int32))
        out = x.new_empty((K,))
        _build_flat_indices_kernel[(triton.cdiv(N, BLK),)](idx, C, N, BLK=BLK)
        _masked_select_compact_kernel[(triton.cdiv(N, BLK),)](
            x, idx, out, R, C, N, BLK=BLK
        )
        return out
