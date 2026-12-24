import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_mlp_expm1_kernel(X, W, B, Out, M, N, K,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # X: (M, K) float32, W: (K, N) float32 (i.e. Linear weight), B: (N,) float32
    # Out: (M, N) float32
    # y = x @ W^T + b ; z = silu(y) ; out = expm1(z)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in tl.range(0, K, BLOCK_K):
        w_ptrs = W + (offs_k[:, None] + _k) * N + offs_n[None, :]
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]
    z = acc / (1.0 + tl.exp(-acc))          # silu
    res = tl.exp(z) - 1.0                    # expm1
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()
        M, K = x.shape
        N = self.in_features

        # NPU bf16 tensors hold their value as fp32 in the container storage.
        # Read that fp32 container view so the Triton matmul operates in float32.
        xd = x.view(torch.float32)
        wd = weight.view(torch.float32)
        bd = bias.view(torch.float32)

        out32 = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_mlp_expm1_kernel[grid](xd, wd, bd, out32, M, N, K,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out32
