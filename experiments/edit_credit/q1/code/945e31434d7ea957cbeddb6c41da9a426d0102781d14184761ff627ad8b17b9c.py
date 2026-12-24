import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_mm_mul_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    K, M,
    BLOCK_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # out[i, j] = (sum_k x[i,k] * weight[j,k]) * bias[j], zeroed where j < i.
    # This is torch.triu(torch.matmul(x, weight.t())) * bias computed in Triton.
    # x is (B, K) row-major; weight is (M, K) row-major.
    # A = x, Bm = weight^T (i.e. Bm[k, j] = weight[j, k]).
    # matmul = A @ Bm = x @ weight^T.
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_i = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_j = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        kk = k + offs_k
        km = kk < K
        # A tile: (BLOCK_B, BLOCK_K), A[i, k] = x[i, k]
        a = tl.load(x_ptr + offs_i[:, None] * K + kk[None, :],
                    mask=(offs_i[:, None] < K) & km[None, :], other=0.0)
        # Bm tile: (BLOCK_K, BLOCK_M), Bm[k, j] = weight[j, k]
        bm = tl.load(w_ptr + offs_j[None, :] * K + kk[:, None],
                     mask=(offs_j[None, :] < M) & km[:, None], other=0.0)
        acc += tl.dot(a, bm)
    bias = tl.load(b_ptr + offs_j, mask=offs_j < M, other=0.0)
    val = acc * bias[None, :]
    # upper-triangular mask: keep where col j >= row i
    val = tl.where(offs_j[None, :] >= offs_i[:, None], val, 0.0)
    tl.store(out_ptr + offs_i[:, None] * M + offs_j[None, :], val,
             mask=(offs_i[:, None] < K) & (offs_j[None, :] < M))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        self.weight = self.weight.contiguous()
        self.bias = self.bias.contiguous()
        B, K = x.shape
        M = self.out_features
        out = torch.empty((B, M), dtype=x.dtype, device=x.device)
        BLOCK_B = triton.next_power_of_2(B)
        BLOCK_M = triton.next_power_of_2(M)
        # K is tiny (3); pad to a power of two >= 16 for a valid tl.dot reduction dim.
        BLOCK_K = max(triton.next_power_of_2(K), 16)
        _triu_mm_mul_kernel[(triton.cdiv(B, BLOCK_B), triton.cdiv(M, BLOCK_M))](
            x, self.weight, self.bias, out,
            K, M,
            BLOCK_B=BLOCK_B,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out
