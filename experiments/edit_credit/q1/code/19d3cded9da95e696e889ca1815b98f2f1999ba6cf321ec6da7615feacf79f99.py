import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Single Triton kernel computing the whole operator in one launch:
#   y[m] = mean_j( selu( sum_k x[m,k] * W[j,k] + bias[j] ) )
#
# Grid = (M,).  Each program handles one row m:
#   row[m,k] = x[m,k]                          (loaded once)
#   out[m,j] = sum_k row[m,k] * W[j,k]         (2-D tl.dot: [1,K] @ [K,N])
#   y[m]     = mean_j selu(out[m,j] + bias[j])
#
# The reduction over K is tiled; the [1,K] x-row and [K,N] W-tile give a
# standard 2-D tl.dot (no transposed 1-D trick), so it compiles on the
# backend.  SELU matches torch.nn.functional.selu:
#   scale * where(z > 0, z, alpha * (exp(z) - 1))
#   scale = 1.0507009873554804934193349852946
#   alpha = 1.67326324235437728401776972154197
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

    # x tile: [1, BLOCK_K]  (row m)
    x_ptrs = X + pid * stride_xm + offs_k[None, :] * stride_xk
    # w tile: [BLOCK_K, BLOCK_N]  (W is [N, K]; j -> row, k -> col)
    w_ptrs = W + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((1, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs)                       # [1, BLOCK_K]
        w = tl.load(w_ptrs)                       # [BLOCK_K, BLOCK_N]
        acc = tl.dot(x, w, acc)                    # [1, BLOCK_N]
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    out = tl.sum(acc, 0)                          # [BLOCK_N]
    b = tl.load(B + offs_n)                       # [BLOCK_N]
    z = out + b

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

        y = torch.empty((M,), dtype=x.dtype, device=x.device)

        BLOCK_N = 256
        BLOCK_K = 64
        _fused_selu_linear_mean_kernel[(M,)](
            x, W, bias, y,
            N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return y
