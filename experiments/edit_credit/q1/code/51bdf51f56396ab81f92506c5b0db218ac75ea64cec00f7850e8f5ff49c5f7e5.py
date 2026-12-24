import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#     x = tanh(x) -> hardswish(x) -> Linear(in_features, in_features)
#   hardswish(x) = x * relu6(x + 3) / 6
#   Linear:      y = h @ W^T + b      (W: (out,in) -> (in,out))
#
# Single fused Triton kernel (one launch per forward):
#   - load each row-tile of the input x, apply tanh then hardswish in fp32,
#     fold that value into the A operand, and run an fp32-accumulated tl.dot;
#   - add bias and store the Linear output.
#   C[m,n] = sum_k hardswish(tanh(x[m,k])) * W[n,k] + b[n]
# ---------------------------------------------------------------------------


@triton.jit
def _tanh_hs_linear_kernel(
    x_ptr, w_ptr, bias_ptr, c_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # C (M x N) = H (M x K) @ W (N x K)^T + bias (N)
    # H[m,k] = hardswish(tanh(x[m,k]))  computed on the fly from x
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    a_mask = offs_m[:, None] < M
    w_mask = offs_n[None, :] < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        xk = tl.load(x_ptrs, mask=a_mask, other=0.0).to(tl.float32)
        # tanh then hardswish: h = t * relu6(t + 3) / 6
        t = tl.math.tanh(xk)
        hk = t * tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0) / 6.0
        hk = hk.to(w_ptr.dtype.element_ty)
        wk = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc = tl.dot(hk, wk, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias

        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tanh_hs_linear_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
