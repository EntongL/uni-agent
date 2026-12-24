import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
    X, W, B, OUT,
    M, K, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a_ptrs = X + offs_m[:, None] * K + (offs_k + 0)[None, :]
        w_ptrs = W + offs_n[None, :] * K + (offs_k + 0)[:, None]
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)

    b_ptrs = B + offs_n
    b = tl.load(b_ptrs)
    acc = acc + b[None, :]

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    e = tl.exp(-acc)
    y = acc / (1.0 + e)
    # expm1(y) = exp(y) - 1
    res = tl.exp(y) - 1.0

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        w = torch.empty((in_features, in_features), dtype=torch.float32)
        b = torch.empty((in_features,), dtype=torch.float32)
        torch.nn.init.normal_(w, mean=0.0, std=(2.0 / in_features) ** 0.5)
        torch.nn.init.zeros_(b)
        self.register_parameter("weight", nn.Parameter(w))
        self.register_parameter("bias", nn.Parameter(b))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.in_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_linear_expm1_kernel[grid](
            x, self.weight, self.bias, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
