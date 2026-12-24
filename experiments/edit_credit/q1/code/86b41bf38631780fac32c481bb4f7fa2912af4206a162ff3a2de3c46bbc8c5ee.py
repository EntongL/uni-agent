import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K, L,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M

    # hidden = x @ w1.T + b1   (w1 is [N, K])
    a_ptrs = x_ptr + (offs_m[:, None] * K) + tl.arange(0, BK)[None, :]
    b_ptrs = w1_ptr + (offs_n[:, None] * K) + tl.arange(0, BK)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK
    bias1 = tl.load(b1_ptr + offs_n)
    hidden = acc + bias1[None, :]

    # out = hidden @ w2.T + b2  (w2 is [L, N])
    # out tile: [BM, BN2]
    offs_l = tl.arange(0, BN2)
    c_ptrs = w2_ptr + (offs_l[:, None] * N) + tl.arange(0, BK2)[None, :]
    acc2 = tl.zeros((BM, BN2), dtype=tl.float32)
    for k in range(0, N, BK2):
        h = hidden[:, k:k + BK2]
        c = tl.load(c_ptrs)
        acc2 += tl.dot(h, tl.trans(c))
        c_ptrs += BK2
    bias2 = tl.load(b2_ptr + offs_l)
    result = acc2 + bias2[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * L) + offs_l[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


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
        out = torch.empty((x.shape[0], self.output_features), device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.hidden_features
        K = self.input_features
        L = self.output_features

        BM = _next_pow2(M)
        BN = 64
        BK = 32
        BN2 = _next_pow2(L)
        BK2 = 64

        grid = (1 * (N // BN),)
        _fused_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, N, K, L,
            BM=BM, BN=BN, BK=BK, BN2=BN2, BK2=BK2,
        )
        return out
