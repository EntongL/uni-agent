import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_kernel(X_ptr, Y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X_ptr + offs, mask=mask)
    y = tl.maximum(tl.minimum(x, 1.0), 0.0)
    tl.store(Y_ptr + offs, y, mask=mask)


@triton.jit
def _matmul_bias_kernel(
    A_ptr, W_ptr, Bias_ptr, C_ptr,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=C_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
        # W has shape (N, K), contiguous: W[n, k] at n*K + k
        w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)

    if HAS_BIAS:
        bias = tl.load(Bias_ptr + offs_n)
        acc = acc + bias[None, :]

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias

        x = x.contiguous()
        xc = torch.empty_like(x)
        n_elements = x.numel()
        CB = 1024
        _clip_kernel[(triton.cdiv(n_elements, CB),)](x, xc, n_elements, BLOCK_SIZE=CB)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _matmul_bias_kernel[grid](
            xc, weight, bias, out,
            M, N, K,
            HAS_BIAS=bias is not None,
            BM=BM, BN=BN, BK=BK,
        )
        return out
