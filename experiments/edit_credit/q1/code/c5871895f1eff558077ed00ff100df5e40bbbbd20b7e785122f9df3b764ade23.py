import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x has shape (M, N). out has shape (N, M).
    # out[j, i] = softmax over i of x[i, j]
    j = tl.program_id(0)
    if j >= N:
        return
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    col = tl.load(x_ptr + offs_m * N + j, mask=mask_m, other=float('-inf'))
    col_max = tl.max(col, axis=0)
    exp = tl.exp(col - col_max)
    denom = tl.sum(exp, axis=0)
    result = exp / denom
    tl.store(out_ptr + j * M + offs_m, result, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        grid = (N,)
        _transpose_softmax_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=1)
        return out
