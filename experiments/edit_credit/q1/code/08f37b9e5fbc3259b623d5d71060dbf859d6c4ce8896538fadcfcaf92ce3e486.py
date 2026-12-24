import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused per-row kernel (single Triton kernel for the whole operator):
#   y[b] = mean_j( selu( sum_k x[b,k] * W[j,k] + bias[j] ) )
# SELU (matches torch.nn.functional.selu):
#   scale * where(z > 0, z, alpha * (exp(z) - 1))
# Grid is (batch,); each program loops over the K reduction in tiles.
# x tile is [K,1] -> transposed to [1,K]; w tile is loaded as [K,N].
# ---------------------------------------------------------------------------
@triton.jit
def _fused_selu_linear_mean_kernel(
    X, W, B, Y,
    N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + pid * stride_xm + offs_k[:, None] * stride_xk
    w_ptrs = W + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs)              # [BLOCK_K, 1]
        w = tl.load(w_ptrs)              # [BLOCK_K, BLOCK_N]
        acc = tl.dot(tl.trans(x), w, acc)  # [1,K] @ [K,N] -> [1,N]
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    b = tl.load(B + offs_n)
    z = acc + b
    y = 1.0507009873554804934193349852946 * tl.where(
        z > 0, z, 1.0507009873554804934193349852946 * (tl.exp(z) - 1.0)
    )
    mean = tl.sum(y) / N
    tl.store(Y + pid, mean)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        # keep the reference's attribute shape for compatibility
        self.register_buffer("weight", self.linear.weight)
        self.register_buffer("bias", self.linear.bias)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        x = x.contiguous()
        W = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()

        y = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_K = 64
        BLOCK_N = 128
        _fused_selu_linear_mean_kernel[(M,)](
            x, W, bias, y,
            N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return y
