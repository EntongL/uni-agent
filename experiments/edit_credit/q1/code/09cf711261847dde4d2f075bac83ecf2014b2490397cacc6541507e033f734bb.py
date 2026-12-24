import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_mm_mul_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    # One program per output row.  x is (N, K), weight is (M, K), bias is (M,).
    # out[i, j] = x[i, :] . weight[j, :] * bias[j]  if j >= i else 0
    row = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_N)
    # load x row: (K,)
    x_row = tl.load(x_ptr + row * N + offs_k, mask=offs_k < N, other=0.0)
    acc = tl.zeros((BLOCK_N,), dtype=x_row.dtype)
    for k in range(0, N):
        # weight[j, k] for all j
        wcol = tl.load(w_ptr + offs_j * N + k, mask=(offs_j < BLOCK_N), other=0.0)
        acc += wcol * x_row[k]
    bias = tl.load(b_ptr + offs_j, mask=offs_j < BLOCK_N, other=0.0)
    val = acc * bias
    # triu: keep where j >= row
    val = tl.where(offs_j >= row, val, 0.0)
    tl.store(out_ptr + row * BLOCK_N + offs_j, val, mask=offs_j < BLOCK_N)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        self.weight = self.weight.contiguous()
        self.bias = self.bias.contiguous()
        B, K = x.shape
        M = self.out_features
        N = K  # weight is (M, K), reduction dim = K
        out = torch.empty((B, M), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(M, 16))
        _triu_mm_mul_kernel[(B,)](
            x, self.weight, self.bias, out,
            N,
            BLOCK_N=BLOCK_N,
        )
        return out
