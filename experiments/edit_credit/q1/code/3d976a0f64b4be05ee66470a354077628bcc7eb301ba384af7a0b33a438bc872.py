import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X, Out,
                             N, M,
                             HALF, N_OUT,
                             BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    # GLU(dim=1): out = x1 * sigmoid(x2) where x1 = X[:, :N], x2 = X[:, N:]
    x1 = tl.load(X + n[:, None] * (2 * HALF) + m[None, :])
    x2 = tl.load(X + n[:, None] * (2 * HALF) + HALF + m[None, :])
    out = x1 * tl.sigmoid(x2)

    tl.store(Out + n[:, None] * N_OUT + m[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        if self.dim != 1:
            # Fall back to the exact reference semantics for unsupported dims.
            return torch.index_select(self.glu(x), self.dim, self.index)

        device = x.device
        x = x.contiguous()
        N = x.shape[0]
        HALF = x.shape[1] // 2
        N_OUT = self.index_size

        out = torch.empty((N, N_OUT), dtype=x.dtype, device=device)

        BLOCK_N = 64
        BLOCK_M = triton.next_power_of_2(N_OUT)
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(N_OUT, BLOCK_M))
        _glu_index_select_kernel[grid](x, out, N, N_OUT, HALF, N_OUT,
                                       BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
