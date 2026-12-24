import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_leaky_relu_kernel(
    x, W, b, out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x + (offs_m[:, None] * K + offs_k[None, :])
    # W is (N, K), we compute x (M,K) @ W.T (K,N)
    w_ptrs = W + (offs_n[None, :] * K + offs_k[:, None])

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=torch.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.)
        bmat = tl.load(w_ptrs, mask=mask_n[None, :], other=0.)
        acc += tl.dot(a, bmat)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b + offs_n, mask=mask_n, other=0.)
    acc += bias[None, :]

    # mish: x * tanh(softplus(x)), softplus(x) = ln(1 + exp(x))
    xf = acc
    # softplus stable
    sp = tl.log(1.0 + tl.exp(-tl.abs(xf))) + tl.maximum(xf, 0)
    # tanh(z) = (e^z - e^-z)/(e^z + e^-z) ; use stable form with exp(-2*|z|)
    a_z = tl.abs(sp)
    ek = tl.exp(-2.0 * a_z)
    tanh_sp = tl.where(sp >= 0, (1.0 - ek) / (1.0 + ek), -(1.0 - ek) / (1.0 + ek))
    mishv = xf * tanh_sp

    # leaky_relu negative_slope=0.01
    lr = tl.where(mishv > 0, mishv, 0.01 * mishv)

    out_ptrs = out + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(out_ptrs, lr.to(out.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_mish_leaky_relu_kernel[grid](
            x, W, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
