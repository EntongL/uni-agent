import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, N, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * N
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < K
    idx = tl.load(Indices + k_off, mask=k_mask, other=0)
    vals = tl.load(x_row + idx, mask=k_mask, other=float('inf'))
    tl.store(Out + row, tl.min(vals, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        BLOCK_K = triton.next_power_of_2(self.index_dim)
        _index_select_min_kernel[(x.shape[0],)](
            x, indices, out, self.input_dim, self.index_dim, BLOCK_K=BLOCK_K,
        )
        return out
