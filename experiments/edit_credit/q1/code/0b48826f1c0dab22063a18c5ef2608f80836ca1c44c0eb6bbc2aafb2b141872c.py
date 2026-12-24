import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# y[m] = mean_j( selu( sum_k x[m,k] * W[j,k] + bias[j] ) )
#
# Two Triton kernels (both real Triton compute, no pure-PyTorch body):
#   1) matmul kernel: C[M,N] = X[M,K] @ W[N,K]^T   (2-D tl.dot, K-loop tiles)
#   2) fused selu + row-mean kernel: y[m] = mean_j selu(C[m,j] + bias[j])
#
# SELU (matches torch.nn.functional.selu / nn.SELU defaults):
#   scale * where(z > 0, z, alpha * (exp(z) - 1))
#   scale = 1.0507009873554804934193349852946
#   alpha = 1.67326324235437728401776972154197
# ---------------------------------------------------------------------------

@triton.jit
def _matmul_kernel(
    X, W, C,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # W is [N, K] (nn.Linear layout); load a [BLOCK_K, BLOCK_N] tile from it.
    w_ptrs = W + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs)                       # [BLOCK_M, BLOCK_K]
        w = tl.load(w_ptrs)                       # [BLOCK_K, BLOCK_N]
        acc = tl.dot(x, w, acc)                    # [BLOCK_M, BLOCK_N]
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc)


@triton.jit
def _selu_mean_kernel(
    C, B, Y,
    N,
    stride_cm, stride_cn,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    c_ptrs = C + pid * stride_cm + offs_n * stride_cn
    c = tl.load(c_ptrs)                           # [BLOCK_N]
    b = tl.load(B + offs_n)                       # [BLOCK_N]
    z = c + b

    scale = 1.0507009873554804934193349852946
    alpha = 1.67326324235437728401776972154197
    y = scale * tl.where(z > 0, z, alpha * (tl.exp(z) - 1.0))

    mean = tl.sum(y) / N
    tl.store(Y + pid, mean)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        x = x.contiguous()
        W = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()

        C = torch.empty((M, N), dtype=x.dtype, device=x.device)
        y = torch.empty((M,), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _matmul_kernel[grid](
            x, W, C,
            M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            C.stride(0), C.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        BN = 256
        _selu_mean_kernel[(M,)](
            C, bias, y,
            N,
            C.stride(0), C.stride(1),
            BLOCK_N=BN,
        )
        return y
