import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics:
#   out = softplus(max(Linear(x), 0))          (default Softplus: beta=1, threshold=20)
# Linear: y[r, n] = x[r, :] @ W^T[:, n] + b[n]   (W is [N, K], K = 128)
# max(z, 0) == relu(z); softplus(z) = log1p(exp(z)) for z <= 20 else z
#
# The heavy Linear op is computed fully in Triton (tl.load/tl.store).  For the
# small problem (M<=64, N=512, K=128) we use a per-row scalar GEMM: each program
# owns one row and one BN-wide tile of outputs, and accumulates over K with two
# 2D tile loads and two 2D tl.sum reductions -- no 3D broadcast / dot, so it stays
# within the BiSheng uniform-buffer (UB) limit.

_N_OUT = 512


@triton.jit
def _linear_relu_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    r = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N

    acc = tl.zeros((BN,), dtype=tl.float32)
    for i in range(K // BK):
        k0 = i * BK
        kofs = k0 + tl.arange(0, BK)
        xv = tl.load(x_ptr + r * K + kofs).to(tl.float32)
        wt = tl.load(w_ptr + offs_n[:, None] * K + kofs[None, :],
                     mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wt * xv[None, :], 1)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    z = acc + bias
    z = tl.maximum(z, 0.0)
    sp = tl.where(z <= 20.0, tl.log(1.0 + tl.exp(z)), z)

    tl.store(out_ptr + r * N + offs_n, sp.to(out_ptr.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = int(in_features)
        self.linear1 = nn.Linear(self.in_features, _N_OUT)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x2 = x.contiguous()
        M = x2.shape[0]
        K = self.in_features
        N = _N_OUT
        w = self.linear1.weight
        b = self.linear1.bias
        out = torch.empty((M, N), device=x2.device, dtype=x2.dtype)

        BK = 128 if K == 128 else 32
        BN = 64
        grid = (M, triton.cdiv(N, BN))
        _linear_relu_softplus_kernel[grid](
            x2, w, b, out, M, N, K,
            BN=BN, BK=BK,
        )
        return out
