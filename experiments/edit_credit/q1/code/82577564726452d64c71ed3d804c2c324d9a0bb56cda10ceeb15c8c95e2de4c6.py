import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, M, N, IDX_DIM,
                             BLOCK_M: tl.constexpr, BLOCK_IDX: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // N
    col = pid % N
    idx = tl.load(Indices + col)
    val = tl.load(X + row * N + idx)
    tl.store(Out + row * N + col, val)


@triton.jit
def _min_kernel(In, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.full([1], float('inf'), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        v = tl.load(In + row * N + offs, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, tl.min(v))
    tl.store(Out + row, acc)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        M = x.shape[0]
        N = self.index_dim
        selected = torch.empty((M, N), dtype=x.dtype, device=x.device)
        _index_select_min_kernel[(M * N,)](
            x, indices, selected, M, self.input_dim, N,
            BLOCK_M=1, BLOCK_IDX=1,
        )
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        _min_kernel[(M,)](
            selected, out, N, BLOCK_N=triton.next_power_of_2(N),
        )
        return out
