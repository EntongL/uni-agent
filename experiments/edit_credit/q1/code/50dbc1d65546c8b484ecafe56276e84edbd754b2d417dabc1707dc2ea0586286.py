import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, M, N, K,
                             BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    idx = tl.load(Indices + offs_k, mask=mask_k, other=0)
    vals = tl.load(X + row * N + idx, mask=mask_k, other=float('inf'))
    result = tl.min(vals, axis=0)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.index_dim = index_dim

    def forward(self, x, indices):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _index_select_min_kernel[grid](
            x, indices, out, x.shape[0], x.shape[1], indices.shape[0],
            BLOCK_M=1, BLOCK_K=triton.next_power_of_2(indices.shape[0]),
        )
        return out
