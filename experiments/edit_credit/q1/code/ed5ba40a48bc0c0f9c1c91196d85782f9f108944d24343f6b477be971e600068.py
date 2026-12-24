import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_or_transpose_1d(
    X_ptr,
    OUT_ptr,
    NM,        # total elements N*M
    M,         # cols of X
    NPROG,     # number of programs (grid size)
    BLOCK_SIZE: tl.constexpr,
):
    # Fixed grid of NPROG programs; each loops over tiles of BLOCK_SIZE linear out idx.
    # out flat index k -> i = k // M (row), j = k % M (col).
    # out[k] = (relu(X[i,j]) > 0) OR (relu(X[j,i]) > 0)
    # X[i,j] offset = i*M + j = k.   X[j,i] offset = j*M + i.
    start = tl.program_id(0) * BLOCK_SIZE
    step = NPROG * BLOCK_SIZE

    for base in tl.range(start, NM, step):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < NM

        i = offs // M
        j = offs % M

        # forward load: X flat offset == offs (since i*M+j == offs)
        a = tl.load(X_ptr + offs, mask=mask, other=0.0)
        ra = tl.maximum(a, 0.0)

        # transposed element X[j, i] flat offset = j*M + i
        toff = j * M + i
        b = tl.load(X_ptr + toff, mask=mask, other=0.0)
        rb = tl.maximum(b, 0.0)

        res = (ra > 0.0) | (rb > 0.0)
        tl.store(OUT_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        N = x.shape[0]
        M = x.shape[1]
        NM = N * M
        x = x.contiguous()
        out = torch.empty((N, M), device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 256
        NPROG = 256
        _relu_or_transpose_1d[(NPROG,)](x, out, NM, M, NPROG, BLOCK_SIZE=BLOCK_SIZE)
        return out
