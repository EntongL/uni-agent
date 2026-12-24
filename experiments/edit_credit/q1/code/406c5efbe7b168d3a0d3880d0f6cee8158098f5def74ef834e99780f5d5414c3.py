import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    X,
    Y,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    # Single program performs a sequential inclusive scan over a flat 1-D view,
    # then subtracts 1 (matching torch.cumsum(x, dim) - 1).
    acc = tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty)
    for start in range(0, n, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        x = tl.load(X + offs, mask=mask, other=0.0)
        # acc holds the exclusive prefix sum of all prior elements.
        y = tl.cumsum(x, axis=0) + acc - 1
        tl.store(Y + offs, y, mask=mask)
        # Inclusive sum of this tile == running sum for the next tile.
        acc += tl.sum(x, axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = self.dim
        ndim = x.dim()
        if dim < 0:
            dim = ndim + dim

        # Permute so the cumulative axis becomes the last (contiguous) dim; a
        # flat sequential scan then matches torch.cumsum(x, dim).
        perm = list(range(ndim))
        perm[dim], perm[ndim - 1] = perm[ndim - 1], perm[dim]
        inv = [0] * ndim
        if ndim > 1:
            inv[dim] = ndim - 1
            inv[ndim - 1] = dim
            for i in range(ndim):
                if i != dim and i != ndim - 1:
                    inv[i] = i
        else:
            inv[0] = 0

        moved = x.permute(perm)
        shape = moved.shape
        N = int(shape[-1]) if ndim > 0 else 0
        M = int(moved.numel() // N) if N > 0 else 0

        out = torch.empty_like(moved, dtype=self.dtype)
        if M > 0 and N > 0:
            grid = (M,)
            _cumsum_sub_kernel[grid](moved, out, N, BLOCK_SIZE=1024)

        return out.permute(inv)
