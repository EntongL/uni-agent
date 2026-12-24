import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_tanh_pow_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXPO: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
        xk = tl.load(x_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0.0)
        wk = tl.load(w_ptrs, mask=(n_mask[None, :] & k_mask[:, None]), other=0.0)
        acc += tl.dot(xk, wk)

    b_ptrs = b_ptr + offs_n
    bias = tl.load(b_ptrs, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    # tanh
    acc = 2.0 * tl.sigmoid(2.0 * acc) - 1.0
    # pow EXPO (small positive integer exponent) via explicit multiplication
    if EXPO == 1:
        acc = acc
    elif EXPO == 2:
        acc = acc * acc
    elif EXPO == 3:
        acc = acc * acc * acc
    elif EXPO == 4:
        acc = acc * acc
        acc = acc * acc
    else:
        p = acc
        for _e in tl.static_range(1, EXPO):
            p = p * acc
        acc = p

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=(m_mask[:, None] & n_mask[None, :]))


def _block(dim, cap):
    if dim <= cap:
        return dim
    return cap


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = int(exponent)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x2d = x.reshape(-1, self.in_features)
        M, K = x2d.shape
        N = self.out_features

        y = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)

        # tile counts must equal cdiv(dim, BLOCK) so covered elems == dim;
        # BLOCK must divide dim (dim is power-of-two), so BLOCK <= dim.
        BM = _block(M, 32)
        BN = _block(N, 64)
        BK = _block(K, 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_tanh_pow_kernel[grid](
            x2d, self.linear.weight, self.linear.bias, y,
            M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            EXPO=self.exponent,
        )
        return y.view(x.shape)
