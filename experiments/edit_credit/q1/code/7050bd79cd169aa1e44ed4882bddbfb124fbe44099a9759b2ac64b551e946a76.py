import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(
    X_ptr,
    OUT_ptr,
    R,            # number of rows
    C,            # number of cols
    srow,         # row stride (elements)
    scol,         # col stride (elements)
    DIAG_LEN,     # min(R, C)
    BLOCK_SIZE: tl.constexpr,
):
    # Single program reduces the main diagonal of a 2D tensor to its mean.
    base = X_ptr
    offs = tl.arange(0, BLOCK_SIZE)

    total = tl.zeros((BLOCK_SIZE,), dtype=X_ptr.dtype.element_ty)
    # Loop over diagonal in tiles of BLOCK_SIZE.
    for start in tl.range(0, DIAG_LEN, BLOCK_SIZE):
        idx = start + offs
        mask = idx < DIAG_LEN
        # element x[idx, idx]
        addr = base + idx * srow + idx * scol
        vals = tl.load(addr, mask=mask, other=0.0)
        total += vals

    s = tl.sum(total, 0)
    mean = s / tl.cast(DIAG_LEN, X_ptr.dtype.element_ty)
    tl.store(OUT_ptr, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            # Degenerate: treat as a single row vector; diag of 1-D is itself.
            R = 1
            C = x.shape[0]
            srow = 0
            scol = 1
            xd = x
        else:
            R = x.shape[0]
            C = x.shape[1]
            srow = x.stride(0)
            scol = x.stride(1)
            xd = x

        diag_len = min(R, C)
        if diag_len <= 0:
            # torch.mean of empty diag -> nan; mirror via a zero-len guard.
            out = torch.full((), float("nan"), dtype=x.dtype, device=x.device)
            return out

        out = torch.empty((), dtype=x.dtype, device=x.device)

        # Choose a block size that is a power of two >= diag_len but capped.
        BLOCK_SIZE = max(1, triton.next_power_of_2(diag_len))
        # Keep block within sane bounds.
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024

        _diag_mean_kernel[(1,)](
            xd,
            out,
            R,
            C,
            srow,
            scol,
            diag_len,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
