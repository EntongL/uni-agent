import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_add_kernel(OUT, BIAS,
                     M, N,
                     BM: tl.constexpr, BN: tl.constexpr):
    # Adds row-wise bias BIAS[N] to OUT[M, N] in place.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
    tl.store(ptrs, x + bias[None, :], mask=mask)


def _add_bias(out, bias, M, N):
    BM, BN = 64, 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _bias_add_kernel[grid](out, bias, M, N, BM=BM, BN=BN, num_warps=4)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

    def forward(self, x):
        x = x.contiguous()
        # GEMM1 = x @ W1^T (cublas), bias1 added via Triton kernel.
        h = torch.matmul(x, self.weight1.t())
        _add_bias(h, self.bias1, h.shape[0], h.shape[1])
        # GEMM2 = h @ W2^T (cublas), bias2 added via Triton kernel.
        y = torch.matmul(h, self.weight2.t())
        _add_bias(y, self.bias2, y.shape[0], y.shape[1])
        return y
