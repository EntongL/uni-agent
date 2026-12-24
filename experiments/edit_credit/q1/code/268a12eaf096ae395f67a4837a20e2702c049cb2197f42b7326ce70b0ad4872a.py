import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x has shape (M, N). out has shape (N, M).
    # out[j, i] = softmax over j of x[i, j]
    i = tl.program_id(0)
    if i >= M:
        return
    # load row i of x: shape (N,)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    row = tl.load(x_ptr + i * N + offs_n, mask=mask_n, other=float('-inf'))
    # softmax over N
    row_max = tl.max(row, axis=0)
    exp = tl.exp(row - row_max)
    denom = tl.sum(exp, axis=0)
    result = exp / denom
    # store to out column i: out[j, i] for j in [0, N)
    tl.store(out_ptr + offs_n * M + i, result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _transpose_softmax_kernel[grid](x, out, M, N, BLOCK_M=1, BLOCK_N=BLOCK_N)
        return out
