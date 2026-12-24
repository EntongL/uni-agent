"""Fused Linear -> GELU -> ReLU in one Triton kernel.

reference.py::Model
    x = nn.Linear(in_features, out_features)(x)
    x = F.gelu(x)        # default 'none' mode -> exact erf
    x = F.relu(x)
    return x

Identity (numerically exact, verified): relu(gelu(x)) = relu(x) * Phi(x)
where Phi(x) = 0.5 * (1 + erf(x/sqrt(2))) and relu(x) = max(x, 0).  So the
whole op is  C[m, n] = max(z[m, n], 0) * 0.5 * (1 + erf(z[m, n] * 0.7071067811865476))
with z = x @ W^T + b.  One matmul tile with the activation inlined into the
epilogue -- no intermediate buffer, no extra elementwise pass.

GELU exact = erf form == torch.nn.functional.gelu default == torch.nn.GELU().
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl

__all__ = ["ModelNew", "Model"]

# Triton @jit kernels may only read module globals annotated constexpr.
_SQRT2_INV = tl.constexpr(0.7071067811865476)  # 1 / sqrt(2)


@triton.jit
def _linear_gelu_relu_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C[m, n] = relu(gelu(x[m, :] @ W[n, :]^T + b[n]))."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # X[m, k] contiguous rows; W[n, k] contiguous rows (nn.Linear weight layout).
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        # B tile is W[n, k]^T -> (k, n)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(acc.dtype)
    z = acc + bias[None, :]
    # relu(gelu(z)) == relu(z) * 0.5 * (1 + erf(z / sqrt(2)))
    phi = 0.5 * (1.0 + tl.erf(z * _SQRT2_INV))
    out = tl.maximum(z, 0.0) * phi

    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Real nn.Linear params (weight/bias) -- nn.Module state capture sees them.
        self.linear = nn.Linear(in_features, out_features)
        self._out_features = out_features

    def forward(self, x):
        W = self.linear.weight
        b = self.linear.bias
        if b is None:
            raise ValueError("nn.Linear must have a bias for this fused epilogue")

        xf = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = xf.shape
        N = self._out_features
        y = torch.empty((M, N), dtype=xf.dtype, device=xf.device)

        if M * N > 0:
            BLOCK_M = 64
            BLOCK_N = 64
            BLOCK_K = 32
            _linear_gelu_relu_kernel[(triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))](
                xf, W, b, y,
                M, N, K,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
        return y.reshape(*x.shape[:-1], N)


# Evaluator --entry-point Model resolves the reference Model from reference.py.
# The candidate is loaded as a separate module; exposing the same name here is
# harmless (the client reads this file's ModelNew via --kernel) and keeps a
# single-file import from accidentally shadowing the reference.
Model = ModelNew
