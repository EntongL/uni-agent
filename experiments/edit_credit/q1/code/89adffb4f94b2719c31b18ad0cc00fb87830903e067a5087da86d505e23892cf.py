import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_mul_kernel(X_ptr, OUT_ptr, M, N,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)

    # Masks for bounds checking
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load tile: (BLOCK_M, BLOCK_N)
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # Count nonzeros along M dimension (axis=0) for each column
    nonzero = (x_tile != 0).to(tl.int32)
    nonzero = tl.where(mask_m[:, None], nonzero, 0)
    counts = tl.sum(nonzero, axis=0)  # shape (BLOCK_N,)

    # Multiply: result[i,j] = counts[j] * x[i,j]
    result = x_tile * counts[None, :].to(x_tile.dtype)

    # Store
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        OUT = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _count_nonzero_mul_kernel[grid](x, OUT, M, N,
                                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return OUT
