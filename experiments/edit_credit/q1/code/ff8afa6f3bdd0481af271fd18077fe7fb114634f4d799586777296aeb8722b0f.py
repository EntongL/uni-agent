import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, y_ptr, out_ptr, M, N,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mx = tl.load(x_ptr + offs_m)
    my = tl.load(y_ptr + offs_n)

    # SiLU(t) = t * sigmoid(t) = t / (1 + exp(-t))
    sx = mx / (1.0 + tl.exp(-mx))
    sy = my / (1.0 + tl.exp(-my))

    # out[i, j] = silu(x[i]) + silu(y[j])
    out = sx[:, None] + sy[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_kernel[grid](x, y, out, M, N,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
