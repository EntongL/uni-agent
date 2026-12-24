import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, OUT,
                  M, N,
                  BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    xv = tl.load(ptrs, mask=mask)

    w = tl.load(W + offs_n, mask=mask_n, other=0.0)

    out = tl.where(xv >= 0, xv, w[None, :] * xv)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)
        self.in_features = in_features

    def forward(self, x):
        w = self.prelu.weight
        M, N = x.shape
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        out = torch.empty_like(x)
        _prelu_kernel[grid](x, w, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
