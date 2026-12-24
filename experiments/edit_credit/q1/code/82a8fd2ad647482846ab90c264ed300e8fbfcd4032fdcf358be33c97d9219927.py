import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    X_ptr, O_ptr,
    N,  # x.shape[1]  (the cumsum axis size)
    M,  # x.shape[0]  (rows of x, columns of out)
    BLOCK_M: tl.constexpr,
):
    """
    x : (M, N)  contiguous, row-major.
    out = transpose(x, 0, 1)  -> (N, M)
    out = cumsum(out, dim=1)  -> out[i][j] = sum_{k=0..j} x[k][i]
    So for a fixed column i (axis N), we scan the M axis in order (k ascending),
    accumulating, and store out[i][k] = acc.  Each program owns one column i.
    """
    i = tl.program_id(0)

    # source pointer for x[k][i], k varies -> stride N in memory
    src = X_ptr + i + N  # points to x[0][i]; advancing by N moves k->k+1

    acc = tl.zeros((BLOCK_M,), dtype=O_ptr.dtype.element_ty)
    # out[i][k] -> memory offset i*M + k, contiguous along k
    out_base = O_ptr + i * M

    k = tl.arange(0, BLOCK_M)
    for start in range(0, M, BLOCK_M):
        kk = start + k
        mask = kk < M
        vals = tl.load(src + kk * N, mask=mask)
        acc += vals
        tl.store(out_base + kk, acc, mask=mask)


def _launch(x, dim1, dim2):
    """General handling: fall back to torch for non-(transpose 0,1 + cumsum dim1) cases.
    The concrete reference operator (dim1=0, dim2=1) is computed in Triton."""
    nd = x.dim()
    # Triton fast path covers the reference: transpose(0,1) then cumsum along dim 1.
    if dim1 == 0 and dim2 == 1 and nd == 2:
        M = x.shape[0]  # rows of x
        N = x.shape[1]  # cumsum axis size
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BLOCK_M = 128
        _transpose_cumsum_kernel[(N,)](x, out, N, M, BLOCK_M=BLOCK_M)
        return out
    # Fallback for any other valid transpose/cumsum combination (kept in torch).
    y = torch.transpose(x, dim1, dim2)
    y = torch.cumsum(y, dim=dim2)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return _launch(x, self.dim1, self.dim2)
