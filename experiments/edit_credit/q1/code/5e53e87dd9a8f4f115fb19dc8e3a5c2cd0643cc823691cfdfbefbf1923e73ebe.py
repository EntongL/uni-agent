import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_softplus_relu_kernel(
    X_ptr,      # [M, K] input, contiguous
    Wt_ptr,     # [K, N] = linear1.weight.t(), contiguous
    B_ptr,      # [N] bias
    out_ptr,    # [M, N] result
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NT: tl.constexpr,   # number of K tiles (K // BK, K is a multiple of BK)
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    wt_ptrs = Wt_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.static_range(0, NT):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(wt_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        wt_ptrs += BK * N

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    lin = acc + bias[None, :]

    relu = tl.maximum(lin, 0.0)
    sp = tl.log(1.0 + tl.exp(relu))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, sp, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()
        self.in_features = in_features
        self.out_features = 512

    def forward(self, x):
        x = x.contiguous()
        Wt = self.linear1.weight.t().contiguous()
        b = self.linear1.bias
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        NT = (K + BK - 1) // BK
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_softplus_relu_kernel[grid](x, Wt, b, out, M, N, K, BM=BM, BN=BN, BK=BK, NT=NT)
        return out
