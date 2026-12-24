import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _outer_sigmoid_kernel(
    x_ptr, y_ptr, out_ptr,
    M: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Output shape (M, N).  Row i is indexed by y[i], column j by x[j].
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    y_vals = tl.load(y_ptr + offs_m)          # (BLOCK_M,) row term
    x_vals = tl.load(x_ptr + offs_n)          # (BLOCK_N,) col term

    z = x_vals[None, :] + y_vals[:, None]     # (BLOCK_M, BLOCK_N)
    e = tl.exp(-z)
    sig = 1.0 / (1.0 + e)                     # sigmoid(z)

    out_ptrs = out_ptr + offs_m[:, None] * M + offs_n[None, :]
    tl.store(out_ptrs, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        # Reference uses torch.meshgrid(x, y) (default 'xy' indexing):
        #   gx[i, j] = x[i],  gy[i, j] = y[j]  =>  sig[i, j] = sigmoid(x[i] + y[j])
        # To compute that with the outer kernel below (row term + col term,
        # shape (len(row), len(col))), the row vector must be x (length N=32)
        # and the column vector must be y (length M=64).  The reference's
        # (x, y) argument order is therefore transposed relative to the
        # meshgrid roles: feed y as the kernel's "row" arg and x as "col".
        a = x.contiguous()   # kernel "row" vector  -> x[i]  (length N)
        b = y.contiguous()   # kernel "col" vector  -> y[j]  (length M)

        N = x.numel()
        M = y.numel()

        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(M, BLOCK_N))

        _outer_sigmoid_kernel[grid](a, b, out, M, BLOCK_M, BLOCK_N)
        return out
