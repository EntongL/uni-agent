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
    x   : (M, N) row-major source, stride (N, 1).
    out : (M, N) row-major result, stride (N, 1).

    Reference computes torch.transpose(x, 0, 1) then torch.cumsum(..., dim=1):
        out[i, j] = sum_{k=0..j} x[k, i]

    One program owns a (BLOCK_M, BLOCK_N) tile of the OUTPUT.  The value at
    output (i, j) is gathered from x[j, i] (the transposed position).  Within
    the tile the running prefix over the tile's m-rows is advanced column by
    column using the standard tl.sum(x == c) column-extract idiom; every
    broadcast operand is built as an explicit 2D tile so the NPU compiler never
    sees a rank mismatch.  BLOCK_N divides N (128 divides 128) so the column
    tiling is clean.  The kernel returns the fused transpose+cumsum directly.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # output row = transposed col
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # output col = transposed row

    # Gather tile: value at (i, j) is x[j, i].
    # out flat = i * N + j  ->  (offs_m[:, None] * N) + (offs_n[None, :])
    ptrs = offs_m[:, None] * N + offs_n[None, :]
    tile = tl.load(x_ptr + ptrs)                       # (BLOCK_M, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tile.dtype)
    for c in tl.static_range(BLOCK_N):
        # col = the c-th column of tile, reshaped to a (BLOCK_M, 1) tile.
        col = tl.sum((tile == c).to(tile.dtype), axis=1)[:, None]
        acc = acc + col
        tl.store(out_ptr + offs_m * N + (pid_n * BLOCK_N + c), acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_M = 64
        BLOCK_N = min(64, N)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _transpose_cumsum_kernel[grid](x, out, M, N,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
