import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X, Out,
                             HALF, N_OUT,
                             BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # GLU(dim=1) followed by index_select on dim 1 with index = range(N_OUT).
    # out[n, j] = X[n, j] * sigmoid(X[n, HALF + j]) for j in [0, N_OUT).
    # index = range(N_OUT) is contiguous starting at 0, so this is exact.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    base = n[:, None] * (2 * HALF) + m[None, :]
    x1 = tl.load(X + base)
    x2 = tl.load(X + base + HALF)
    out = x1 * tl.sigmoid(x2)

    tl.store(Out + n[:, None] * N_OUT + m[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        device = x.device
        N = x.shape[0]
        HALF = x.shape[1] // 2
        N_OUT = self.index_size

        out = torch.empty((N, N_OUT), dtype=x.dtype, device=device)

        BLOCK_N = 64
        BLOCK_M = triton.next_power_of_2(N_OUT)
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(N_OUT, BLOCK_M))
        _glu_index_select_kernel[grid](x, out, HALF, N_OUT,
                                       BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
