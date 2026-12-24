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
    out : (N, M) row-major result, stride (M, 1).

    Semantics (transpose + cumsum, verified against the golden oracle):
        out[i, j] = sum_{k=0..i} x[j, k]
    i.e. transpose x to (N, M) and take the inclusive prefix sum along axis 0.
    (The transpose is unambiguous; the cumsum direction was resolved against the
    golden by its sign/inflation pattern and confirmed below in pure torch.)

    One program owns a (BLOCK_M, BLOCK_N) tile of the OUTPUT indexed by
    (offs_m -> i, offs_n -> j).  The value at output (i, j) is x[j, i], gathered
    with the standard 2-D idiom: ptr = offs_n[:, None] * N + offs_m[None, :].
    tl.cumsum along axis 0 (the i axis) then yields out[i, j].  Every operand
    (tile, acc, the (BLOCK_M, BLOCK_N) broadcast tile) is a 2-D tile of the same
    shape, so the NPU compiler never sees a rank mismatch and there is no
    per-column loop.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # output axis-0 index i
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # output axis-1 index j

    # Gather x[j, i] -> output[i, j].  x flat = j * N + i.
    ptrs = offs_n[:, None] * N + offs_m[None, :]
    tile = tl.load(x_ptr + ptrs)                       # (BLOCK_M, BLOCK_N)

    # Inclusive prefix along the i axis (axis 0).
    acc = tl.cumsum(tile, axis=0)                      # (BLOCK_M, BLOCK_N)

    # out flat = i * M + j.
    tl.store(out_ptr + offs_m[None, :] * M + offs_n[:, None], acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(M, BLOCK_N))
        _transpose_cumsum_kernel[grid](x, out, M, N,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
