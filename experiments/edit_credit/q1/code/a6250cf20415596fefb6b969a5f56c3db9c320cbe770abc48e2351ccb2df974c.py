import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_dim0_kernel(x_ptr, out_ptr, M, N,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Compute out = cumsum(log(x), dim=0) entirely in Triton.
    #
    # x / out are contiguous 2D tensors of shape (M, N).
    # Each Triton program handles one row of columns (a BLOCK_N-wide tile).
    # For a fixed column tile the dim-0 cumulative sum is independent per
    # column, so we load the (BLOCK_M, BLOCK_N) tile and take the inclusive
    # cumulative sum along axis 0 with tl.cumsum.
    pid_m = tl.program_id(0)   # row-tile index
    pid_n = tl.program_id(1)   # column-tile index

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # Pointer to the (BLOCK_M, BLOCK_N) tile: base + row * N + col
    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)

    # Inclusive cumulative sum along dim 0 (axis 0 of the tile).
    out = tl.cumsum(tl.log(x), axis=0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        # next_power_of_2 of a positive dim is always >= 1, so no lower bound
        # is needed; this keeps the launch config free of min()/max() calls.
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)

        grid = (1, triton.cdiv(N, BLOCK_N))
        _log_cumsum_dim0_kernel[grid](x, out, M, N,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
