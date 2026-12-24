import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     M, N, S,
                     C: tl.constexpr,
                     BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)

    mask_n = offs_n < N
    mask_s = offs_s < S
    mask2 = mask_n[:, None] & mask_s[None, :]

    # X layout (M, C, N, S): offset = ((m*C + c)*N + n)*S + s
    # OTHER layout (1, N, S): offset = n*S + s
    # OUT layout (M, 1, N, S): offset = ((m*1 + 0)*N + n)*S + s = (m*N + n)*S + s

    xbase = X + (pid_m * C * N * S) + offs_n[:, None] * S + offs_s[None, :]
    acc = tl.full((BLOCK_N, BLOCK_S), 1.0, dtype=tl.float32)
    for c in tl.static_range(C):
        x = tl.load(xbase + c * (N * S), mask=mask2, other=1.0)
        acc = acc * x

    prod_int = acc.to(tl.int64)
    o = tl.load(OTHER + offs_n[:, None] * S + offs_s[None, :], mask=mask2, other=0).to(tl.int64)
    xored = prod_int ^ o
    out = xored.to(tl.float32)

    obase = OUT + (pid_m * N) * S + offs_n[:, None] * S + offs_s[None, :]
    tl.store(obase, out, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        M, C, N, S = x.shape
        out = torch.empty((M, 1, N, S), dtype=x.dtype, device=x.device)

        BLOCK_N = 8
        BLOCK_S = 8
        grid = (M, triton.cdiv(N, BLOCK_N), triton.cdiv(S, BLOCK_S))
        _prod_xor_kernel[grid](x, self.other, out, M, N, S,
                               C=C, BLOCK_N=BLOCK_N, BLOCK_S=BLOCK_S)
        return out


batch_size = 128
input_shape = (batch_size, 3, 64, 64)
other_shape = (1, 64, 64)


def get_inputs():
    return [torch.randn(input_shape)]


def get_init_inputs():
    return [input_shape, other_shape]
