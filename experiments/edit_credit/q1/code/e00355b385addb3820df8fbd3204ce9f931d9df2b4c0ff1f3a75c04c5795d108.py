import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_linear_bias_kernel(X, W, B, Y,
                                M, K, N,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K): y[m,n] = sum_k sig(x[m,k]) * W[n,k]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=Y.dtype.element_ty)
    for _ in range(0, K, BK):
        xmask = mask_m[:, None]
        x = tl.load(x_ptrs, mask=xmask, other=0.0)
        sig = tl.sigmoid(x)
        w = tl.load(w_ptrs)
        acc += tl.dot(sig, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    # add bias: b[n]
    b_ptrs = B + offs_n
    b = tl.load(b_ptrs)
    acc += b[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous()
        M, K = x2.shape
        N = self.linear.weight.shape[0]
        W = self.linear.weight.contiguous()
        b = self.bias.contiguous()
        y = torch.empty((M, N), dtype=x2.dtype, device=dev)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _sigmoid_linear_bias_kernel[grid](x2, W, b, y, M, K, N, BM=BM, BN=BN, BK=BK)
        return y
