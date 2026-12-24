import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    APPLY_HT: tl.constexpr,   # apply hardtanh clamp [0,1] to input tile
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mm = offs_m[:, None] < M
    mn = offs_n[None, :] < N
    mn1 = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        kc = offs_k[None, :] + _ * BLOCK_K
        kmc = (offs_k[:, None] + _ * BLOCK_K) < K
        a = tl.load(a_ptr + offs_m[:, None] * K + kc, mask=mm & (kc < K), other=0.0)
        if APPLY_HT:
            a = tl.maximum(tl.minimum(a, 1.0), 0.0)
        # weight is [N, K] contiguous: w[n, k] at offset n*K + k
        b = tl.load(b_ptr + offs_n[None, :] * K + (offs_k[:, None] + _ * BLOCK_K),
                    mask=mn & kmc, other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32)
    bias = tl.load(bias_ptr + offs_n, mask=mn1, other=0.0).to(tl.float32)
    bias2d = tl.expand_dims(bias, 0)
    acc = acc + bias2d
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :],
             acc.to(c_ptr.dtype.element_ty), mask=mm & mn)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        x = x.contiguous()
        w = w.contiguous()
        b = b.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=w.dtype, device=x.device)
        grid = (triton.cdiv(M, 32), triton.cdiv(N, 32))
        _hardtanh_linear_kernel[grid](x, w, out, b, M, N, K,
                                       BLOCK_M=32, BLOCK_N=32, BLOCK_K=32,
                                       APPLY_HT=True)
        return out
