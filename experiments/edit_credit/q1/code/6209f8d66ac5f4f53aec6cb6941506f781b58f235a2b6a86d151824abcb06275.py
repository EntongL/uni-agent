import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_linear_kernel(X, W, LB, BIAS, OUT,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    m_mask = offs_m < M
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in tl.static_range(K // BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs)
        # apply sigmoid to activation tile before dot
        a = tl.sigmoid(a)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    lb_ptrs = LB + offs_n
    lb = tl.load(lb_ptrs)
    bias_ptrs = BIAS + offs_n
    bias = tl.load(bias_ptrs)

    out = acc + lb[None, :] + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features
        W = self.linear.weight
        LB = self.linear.bias
        BIAS = self.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        if BM < 16:
            BM = 16
        if BN < 16:
            BN = 16
        if BK < 16:
            BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _sigmoid_linear_kernel[grid](
            x, W, LB, BIAS, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
