import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr,
                N, D, HALF,
                BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # x: (N, D) with D = 2*HALF. out: (N, HALF) = x1 * sigmoid(x2)
    # where x1 = x[:, :HALF], x2 = x[:, HALF:2*HALF]
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    nmask = offs_n < N

    x1 = tl.load(x_ptr + offs_n[:, None] * D + offs_d[None, :],
                 mask=nmask[:, None], other=0.0)
    x2 = tl.load(x_ptr + offs_n[:, None] * D + (HALF + offs_d[None, :]),
                 mask=nmask[:, None], other=0.0)

    res = x1 * tl.sigmoid(x2)

    tl.store(out_ptr + offs_n[:, None] * HALF + offs_d[None, :], res,
             mask=nmask[:, None])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        # x: (N, D) raw input; GLU(dim=1) splits D in half -> (N, D//2)
        N, D = x.shape
        HALF = D // 2
        out = torch.empty((N, HALF), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        BLOCK_D = _next_pow2(HALF)
        _glu_kernel[(N // BLOCK_N,)](x, out, N, D, HALF,
                                     BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
        return out
