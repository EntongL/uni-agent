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
    # Output shape (M, N): out[i, j] = sigmoid(x[j] + y[i]).
    # NOTE: this toolchain's tl.sigmoid is a no-op identity, so sigmoid is
    # computed explicitly as 1 / (1 + exp(-z)) using only tl.exp.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    y_vals = tl.load(y_ptr + offs_m)          # (BLOCK_M,)
    x_vals = tl.load(x_ptr + offs_n)          # (BLOCK_N,)

    z = x_vals[None, :] + y_vals[:, None]     # (BLOCK_M, BLOCK_N) raw sum
    e = tl.exp(-z)
    sig = 1.0 / (1.0 + e)                     # sigmoid(z)

    out_ptrs = out_ptr + offs_m[:, None] * M + offs_n[None, :]
    tl.store(out_ptrs, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        M = y.numel()

        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _outer_sigmoid_kernel[grid](x, y, out, M, BLOCK_M, BLOCK_N)
        return out
