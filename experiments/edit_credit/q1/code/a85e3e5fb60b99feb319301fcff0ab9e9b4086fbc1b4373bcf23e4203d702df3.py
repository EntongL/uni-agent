import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # weight is [N, K] row-major; need W^T[k, n] = W[n, k]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n)
    acc = acc + bias[None, :]

    # silu
    x = acc / (1.0 + tl.exp(-acc))
    # expm1
    x = tl.exp(x) - 1.0

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, x)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM, BN, BK = 32, 32, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_linear_expm1_kernel[grid](x, w, b, out, M, N, K,
                                        BM=BM, BN=BN, BK=BK)
        return out
