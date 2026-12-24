import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    """
    x   : (M, N) row-major source, stride (N, 1).
    out : (M, N) row-major result, stride (N, 1).

    Reference computes torch.transpose(x, 0, 1) then torch.cumsum(..., dim=1):
        out[i, j] = sum_{k=0..j} x[k, i]

    One program owns one OUTPUT ROW i (the full width of all N columns).
    offs_n spans every output column, so a single 1-D vector tile[j] = x[j, i]
    is the transposed source row.  A running prefix along j then yields
    out[i, j] = sum_{k=0..j} x[k, i].  The accumulator and the stored tile are
    both exact 1-D (BLOCK_N,) vectors, so the NPU compiler never sees a rank
    mismatch and there is no per-column loop.
    """
    pid_m = tl.program_id(0)
    offs_m = pid_m                       # scalar output row index i
    offs_n = tl.arange(0, BLOCK_N)       # every output column j, 0..N-1

    # Transposed gather: value at output (i, j) is x[j, i].
    # x flat index = j * N + i.
    tile = tl.load(x_ptr + offs_n * N + offs_m)          # (BLOCK_N,)  -> x[j, i]

    # Running prefix over j (axis 0 of the 1-D vector).
    acc = tl.cumsum(tile, axis=0)                        # (BLOCK_N,)

    tl.store(out_ptr + offs_m * N + offs_n, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _transpose_cumsum_kernel[grid](x, out, M, N,
                                       BLOCK_N=BLOCK_N)
        return out
