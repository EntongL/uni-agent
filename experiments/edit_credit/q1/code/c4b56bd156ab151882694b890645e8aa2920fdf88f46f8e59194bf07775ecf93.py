import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    X, OUT,
    N,
    dim,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    """Inclusive cumulative sum along a flattened dimension, minus 1.

    Each program handles one 1D row of length N (the dim being reduced).
    """
    pid = tl.program_id(0)
    # pointer to start of this row in the flattened buffer
    base = pid * N

    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        acc = tl.cumsum(x)
        tl.store(OUT + base + offs, acc - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        ndim = x.dim()
        dim = self.dim % ndim if ndim > 0 else 0

        # Move the reduced dimension to the last axis.
        x_perm = x.movedim(dim, ndim - 1) if ndim > 0 else x
        N = x_perm.shape[-1]
        M = x_perm.numel() // N if N != 0 else 0
        x_flat = x_perm.reshape(M, N)

        out = torch.empty_like(x_flat)

        if M > 0 and N > 0:
            BLOCK_SIZE = triton.next_power_of_2(N)
            _cumsum_sub_kernel[(M,)](
                x_flat, out,
                N, dim, M * N,
                BLOCK_SIZE=BLOCK_SIZE,
            )

        out = out.reshape(orig_shape)
        # Move the reduced dimension back to its original position.
        out = out.movedim(ndim - 1, dim) if ndim > 0 else out
        out = out.to(self.dtype)
        return out
