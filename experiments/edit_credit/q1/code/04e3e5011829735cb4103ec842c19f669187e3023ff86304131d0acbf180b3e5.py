import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softmax_kernel(X, W, OUT,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    w = tl.load(W + offs_n, mask=mask_n, other=0.0)

    # PReLU: x >= 0 ? x : w * x
    pos = tl.where(x >= 0, x, w[None, :] * x)

    # softmax along dim=1 (columns)
    row_max = tl.max(pos, 1)
    e = tl.exp(pos - row_max[:, None])
    s = tl.sum(e, 1)
    out = e / s[:, None]

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, num_parameters, dim):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=0.25)
        self.softmax = dim
        self.in_features = in_features
        self.num_parameters = num_parameters

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _prelu_softmax_kernel[grid](x, self.prelu.weight, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
