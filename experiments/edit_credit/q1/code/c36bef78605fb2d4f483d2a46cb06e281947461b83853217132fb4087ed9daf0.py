import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_linear_bias_kernel(
    X, W, LB, BIAS, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        # x tile: (BM, BK) from X[m, k]
        x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)
        # sigmoid
        x = tl.sigmoid(x)
        # w tile: (BK, BN) from W[n, k] -> W + n*K + k
        w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
        w_mask = mask_n[None, :] & mask_k[:, None]
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(x, w)

    # linear bias: LB[n]
    lb = tl.load(LB + offs_n, mask=mask_n, other=0.0)
    # extra bias: BIAS[n]
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
    acc += (lb + bias)[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight
        lb = self.linear.bias
        bias = self.bias
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _sigmoid_linear_bias_kernel[grid](
            x, weight, lb, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
