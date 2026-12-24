import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K, L,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M

    # Compute full hidden [BM, N] in registers
    offs_n = tl.arange(0, N)
    a_ptrs = x_ptr + (offs_m[:, None] * K) + tl.arange(0, BK)[None, :]
    b_ptrs = w1_ptr + (offs_n[:, None] * K) + tl.arange(0, BK)[None, :]
    acc = tl.zeros((BM, N), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK
    bias1 = tl.load(b1_ptr + offs_n)
    hidden = acc + bias1[None, :]

    # out tile [BM, L] : hidden @ w2.T + b2
    offs_l = pid_l * L + tl.arange(0, L)
    c_ptrs = w2_ptr + (offs_l[:, None] * N) + tl.arange(0, N)[None, :]
    c = tl.load(c_ptrs)
    result = tl.dot(hidden, tl.trans(c))
    bias2 = tl.load(b2_ptr + offs_l)
    result = result + bias2[None, :]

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
        M = x.shape[0]
        N = self.hidden_features
        K = self.input_features
        L = self.output_features

        out = torch.empty((M, L), device=x.device, dtype=x.dtype)

        BM = _next_pow2(M)
        BK = 32
        grid = (M // BM, L // L)
        _fused_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, N, K, L,
            BM=BM, BK=BK,
        )
        return out
