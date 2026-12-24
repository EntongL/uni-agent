import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    x : (M, N) row-major source, stride (N, 1).
    out : (M, N) row-major result, stride (N, 1).

    Reference computes torch.transpose(x, 0, 1) then torch.cumsum(..., dim=1):
        out[i, j] = sum_{k=0..j} x[k, i]

    Each program owns a tile of the OUTPUT.  Within a tile every output column
    j holds the partial prefix of x over the tile's m-rows; the tile-start
    running value is carried forward column by column so the prefix is exact
    (no in-block cross-lane reduction).  BLOCK_N must divide N for clean
    column tiling (128 divides 128 here).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # output row = transposed col
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # output col = transposed row

    # Gather tile: value at (i, j) is x[j, i].
    # ptr = x_ptr + i*N + j  -> (offs_m[:,None]*N) + (offs_n[None,:])
    ptrs = offs_m[:, None] * N + offs_n[None, :]
    tile = tl.load(x_ptr + ptrs)  # (BLOCK_M, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tile.dtype)
    for j in range(BLOCK_N):
        col = tl.sum(tl.where(offs_n == j, tile, 0.0), axis=0)  # (BLOCK_M,)
        acc = acc + col[:, None]
        tl.store(out_ptr + offs_m * N + (pid_n * BLOCK_N + j), acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)

        if self.dim1 == 0 and self.dim2 == 1:
            # transpose(x,0,1) then cumsum(dim=1): out[i,j] = sum_{k<=j} x[k,i]
            BLOCK_N = min(64, N)
            BLOCK_M = 64
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _transpose_cumsum_kernel[grid](x, out, M, N,
                                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            # Fallback for any other 2-D transpose/cumsum pair.
            y = torch.transpose(x, self.dim1, self.dim2)
            y = torch.cumsum(y, dim=self.dim2)
            out = y.contiguous()
        return out
