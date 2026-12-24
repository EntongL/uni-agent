import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_dim1_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X: (M, N) contiguous row-major.  OUT: (M, N//2)
    # out[m, k] = X[m, k] * sigmoid(X[m, k + N//2])   (k in [0, N//2))
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    N2 = N // 2
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    am = rm < M
    ak = rk < N2

    base = X + rm[:, None] * N
    a = tl.load(base + rk[None, :], mask=am[:, None] & ak[None, :], other=0.0)
    b = tl.load(base + (rk[None, :] + N2), mask=am[:, None] & ak[None, :], other=0.0)

    val = a * tl.sigmoid(b)

    om = rm < M
    ok = rk < N2
    tl.store(OUT + rm[:, None] * N2 + rk[None, :], val, mask=om[:, None] & ok[None, :])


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
        x = x.contiguous()
        M, N = x.shape
        N2 = N // 2
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM = 8
        BN = 8
        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _glu_dim1_kernel[grid](x, out, M, N, BM, BN)
        return out
