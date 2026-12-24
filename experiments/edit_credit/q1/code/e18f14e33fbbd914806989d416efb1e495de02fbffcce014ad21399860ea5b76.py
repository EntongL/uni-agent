import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(
    X_ptr,
    OUT_ptr,
    srow,         # row stride (elements)
    scol,         # col stride (elements)
    DIAG_LEN,     # number of main-diagonal elements
    BLOCK_SIZE: tl.constexpr,
):
    # Single program reduces the main diagonal of a 2D tensor to its mean.
    # Diagonal element i is x[i, i]; linear offset = i * srow + i * scol.
    offs = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros((BLOCK_SIZE,), dtype=X_ptr.dtype.element_ty)
    for start in tl.range(0, DIAG_LEN, BLOCK_SIZE):
        idx = start + offs
        mask = idx < DIAG_LEN
        addr = X_ptr + idx * srow + idx * scol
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
        R = x.shape[0]
        C = x.shape[1] if x.dim() > 1 else x.shape[0]
        srow = x.stride(0) if x.dim() > 1 else 0
        scol = x.stride(1) if x.dim() > 1 else 1

        # Main-diagonal length is the shorter of the two extents.
        diag_len = R if R < C else C

        out = torch.empty((), dtype=x.dtype, device=x.device)

        # Power-of-two tile that covers the diagonal in one or more passes.
        BLOCK_SIZE = triton.next_power_of_2(diag_len)
        if BLOCK_SIZE > 2048:
            BLOCK_SIZE = 2048

        _diag_mean_kernel[(1,)](
            x,
            out,
            srow,
            scol,
            diag_len,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
