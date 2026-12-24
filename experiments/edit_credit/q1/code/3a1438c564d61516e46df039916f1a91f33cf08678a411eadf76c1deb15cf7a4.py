import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(X, Out, N, HALF, BLOCK_SIZE: tl.constexpr):
    # Reference: gl = nn.GLU(dim=-1) on x (B, 2*HALF) -> (B, HALF)
    #   gl[b,i] = x[b,i] * sigmoid(x[b, i+HALF])
    # then torch.diag(x[0]) with x[0] a 1-D vector of len N -> 2-D diag matrix (N, N)
    #   out[i,i] = gl[0,i]; out[i,j] = 0 for i != j
    # Batch beyond 0 is dropped by x[0]; only row 0 feeds the diag matrix.
    row = 0
    i = tl.program_id(0)
    lo = tl.load(X + row * (2 * HALF) + i)
    hi = tl.load(X + row * (2 * HALF) + i + HALF)
    dval = lo * tl.sigmoid(hi)

    base = Out + i * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # full row i: zeros, then place dval at column i
    rowval = tl.where(offs == i, dval, 0.0)
    tl.store(base + offs, rowval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        B, K = x.shape  # K == 2*HALF == input_size
        HALF = K // 2
        N = HALF
        dev = x.device
        out = torch.empty((N, N), device=dev, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _glu_diag_kernel[(N,)](x, out, N, HALF, BLOCK_SIZE=BLOCK_SIZE)
        return out
