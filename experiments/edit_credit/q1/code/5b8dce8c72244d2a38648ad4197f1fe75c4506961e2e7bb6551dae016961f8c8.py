import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, Y,
                      M, N, K, in_features,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # logical index i = (m * N + n); channel = i % in_features
    i = offs_m[:, None] * N + offs_n[None, :]
    c = i % in_features

    wptr = W + c
    w = tl.load(wptr, mask=mask, other=0.0)

    xptr = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask, other=0.0)
    e = tl.exp(x)

    out = tl.where(e >= 0.0, e, e * w)

    yptr = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(yptr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        w = self.prelu.weight
        x = x.contiguous()
        if x.dim() == 4:
            M, N, K, L = x.shape
        else:
            shp = x.shape
            L = shp[-1]
            K = shp[-2]
            N = shp[-3]
            M = shp[0]
        x2d = x.view(M, N * K * L)
        N2 = N * K * L
        y = torch.empty_like(x2d)

        BLOCK_M = 16
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N2, BLOCK_N))
        _prelu_exp_kernel[grid](
            x2d, w, y, M, N2, K, self.in_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y.view(M, N, K, L)
