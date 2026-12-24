import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, N, IDX_DIM: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(Indices + tl.arange(0, IDX_DIM))
    vals = tl.load(X + row * N + idx)
    tl.store(Out + row, tl.min(vals, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        _index_select_min_kernel[(x.shape[0],)](
            x, indices, out, self.input_dim, IDX_DIM=self.index_dim
        )
        return out
