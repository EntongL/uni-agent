import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_bias_silu_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    b_lin = tl.load(b_ptr + offs_n)
    bias = tl.load(bias_ptr + offs_n)
    acc = acc + b_lin[None, :] + bias[None, :]

    # silu(x) = x * sigmoid(x)
    x = acc
    sig = tl.sigmoid(x)
    y = x * sig

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight
        b_lin = self.linear.bias
        bias = self.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_bias_silu_kernel[grid](
            x, W, b_lin, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
