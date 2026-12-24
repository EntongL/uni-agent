import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Y, B, N, M, threshold, DIAG):
    # X: [B,N,M] float; Y: [B,4,N,M] bool
    b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    i = pid_i + tl.arange(0, 1)
    j = pid_j + tl.arange(0, 1)
    m = (i < N) & (j < M)

    # load mask[b,i,j] = X[b,i,j] > threshold
    msrc = tl.load(X + b * N * M + i * M + j, mask=m, other=0.0) > threshold

    # A: flip1.trans -> out[i,j]=X[N-1-j, i]
    a = tl.load(X + b * N * M + (N - 1 - j) * M + i, mask=m, other=0.0) > threshold
    # B: trans.flip1 -> out[i,j]=X[j, M-1-i]
    bb = tl.load(X + b * N * M + j * M + (M - 1 - i), mask=m, other=0.0) > threshold
    # C: flip2.trans -> out[i,j]=X[N-1-i, j]
    c = tl.load(X + b * N * M + (N - 1 - i) * M + j, mask=m, other=0.0) > threshold
    # D: trans.flip2 -> out[i,j]=X[i, j]
    d = msrc

    base = Y + b * (4 * N * M)
    tl.store(base + 0 * N * M + i * M + j, a, mask=m)
    tl.store(base + 1 * N * M + i * M + j, bb, mask=m)
    tl.store(base + 2 * N * M + i * M + j, c, mask=m)
    tl.store(base + 3 * N * M + i * M + j, d, mask=m)

    if b == 0 and i == 0 and j == 0:
        tl.store(DIAG + 0, tl.load(X + 0).to(tl.int32))
        tl.store(DIAG + 1, (msrc).to(tl.int32))
        tl.store(DIAG + 2, (a).to(tl.int32))
        tl.store(DIAG + 3, (bb).to(tl.int32))
        tl.store(DIAG + 4, (c).to(tl.int32))
        tl.store(DIAG + 5, (d).to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        B, N, M = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty((B, 4, N, M), dtype=torch.bool)
        diag = torch.empty(8, dtype=torch.int32)
        grid = (B, N, M)
        _diag_kernel[grid](x, out, B, N, M, threshold, diag)
        return out
