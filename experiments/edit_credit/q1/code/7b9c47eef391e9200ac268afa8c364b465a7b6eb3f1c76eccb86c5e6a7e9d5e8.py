import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(X, W, Bias, Out, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_n[None, :] * K) + offs_k[:, None]

    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK * K

    bias = tl.load(Bias + offs_n)
    acc += bias[None, :]

    out_ptrs = Out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=mask_m[:, None])


def _run_matmul_bias(x, weight, bias, out, M, N, K):
    BM = 32
    BN = 64
    BK = 32
    grid = ((M // BM) * (N // BN),)
    _matmul_bias_kernel[grid](x, weight, bias, out, M, N, K,
                              BM=BM, BN=BN, BK=BK)


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M = x.shape[0]
        hidden = self.weight1.shape[0]
        out_feat = self.weight2.shape[0]
        mid = torch.empty((M, hidden), device=x.device, dtype=x.dtype)
        out = torch.empty((M, out_feat), device=x.device, dtype=x.dtype)
        _run_matmul_bias(x, self.weight1, self.bias1, mid, M, hidden, self.weight1.shape[1])
        _run_matmul_bias(mid, self.weight2, self.bias2, out, M, out_feat, hidden)
        return out
