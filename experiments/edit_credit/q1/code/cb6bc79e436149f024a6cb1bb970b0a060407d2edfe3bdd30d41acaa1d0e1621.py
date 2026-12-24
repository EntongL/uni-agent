import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, M, N,
                             BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    idx = tl.load(Indices + offs)
    vals = tl.load(X + row * N + idx)
    tl.store(Out + row, tl.min(vals), mask=row < M)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        _index_select_min_kernel[(M,)](
            x, indices, out, M, N,
            BLOCK_N=triton.next_power_of_2(N),
        )
        return out
