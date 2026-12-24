import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_kernel(X, OUT, M, N, BR: tl.constexpr, BC: tl.constexpr):
    # each program: one (row-block, col-block) tile of OUT, shape (BR, BC)
    pid = tl.program_id(0)
    ncb = tl.cdiv(N, BC)
    pb = pid // ncb
    pc = pid - pb * ncb
    i0 = pb * BR
    j0 = pc * BC
    offs_i = i0 + tl.arange(0, BR)
    offs_j = j0 + tl.arange(0, BC)
    mask_i = offs_i < M
    mask_j = offs_j < N
    mask = mask_i[:, None] & mask_j[None, :]
    a = tl.load(X + offs_i[:, None] * N + offs_j[None, :], mask=mask, other=0.0)
    # transposed term x[j, i]: shape (BR, BC) via offs_j rows, offs_i cols
    bt = tl.load(X + offs_j[None, :] * M + offs_i[:, None],
                 mask=mask_j[:, None] & mask_i[None, :], other=0.0)
    r = (a > 0.0) | (bt > 0.0)
    tl.store(OUT + offs_i[:, None] * N + offs_j[None, :], r, mask=mask)


def _pow2ceil(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BR = min(_pow2ceil(M), 128)
        BC = min(_pow2ceil(N), 128)
        nrb = triton.cdiv(M, BR)
        ncb = triton.cdiv(N, BC)
        grid = (nrb * ncb,)
        _relu_lor_kernel[grid](x, out, M, N, BR=BR, BC=BC)
        return out
