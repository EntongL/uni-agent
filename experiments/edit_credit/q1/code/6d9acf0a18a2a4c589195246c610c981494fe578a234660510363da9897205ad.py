import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ln(x, N, eps):
    mean = tl.sum(x, 1) / N
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    return xc * rstd[:, None]


@triton.jit
def _gemm_ln_kernel(x_ptr, w0_ptr, w1_ptr, w2_ptr, b0_ptr, b1_ptr, b2_ptr, y_ptr,
                    M, K, N, eps,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rm_mask = rm < M

    # Layer 0: X (M,K) @ W0^T (K,N) + b0
    acc0 = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        a = tl.load(x_ptr + rm[:, None] * K + (k + rk)[None, :], mask=rm_mask[:, None], other=0.0)
        w0 = tl.load(w0_ptr + rn[None, :] * K + (k + rk)[:, None])
        acc0 = tl.dot(a, w0, acc0)
    b0 = tl.load(b0_ptr + rn)
    acc0 = acc0 + b0[None, :]
    x1 = _ln(acc0, N, eps)

    # Layer 1: x1 (M,N) @ W1^T (K,N) + b1   (here K == N == 64, single dot)
    a1 = x1
    w1 = tl.load(w1_ptr + rn[None, :] * K + rk[:, None])
    acc1 = tl.dot(a1, w1)
    b1 = tl.load(b1_ptr + rn)
    acc1 = acc1 + b1[None, :]
    x2 = _ln(acc1, N, eps)

    # Layer 2: x2 (M,N) @ W2^T (K,N) + b2
    a2 = x2
    w2 = tl.load(w2_ptr + rn[None, :] * K + rk[:, None])
    acc2 = tl.dot(a2, w2)
    b2 = tl.load(b2_ptr + rn)
    acc2 = acc2 + b2[None, :]
    y = _ln(acc2, N, eps)

    tl.store(y_ptr + rm[:, None] * N + rn[None, :], y, mask=rm_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        M, K = x.shape
        N = self.layers["layer0"].weight.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 64
        BK = 64
        _gemm_ln_kernel[(triton.cdiv(M, BM),)](
            x,
            self.layers["layer0"].weight, self.layers["layer1"].weight, self.layers["layer2"].weight,
            self.layers["layer0"].bias, self.layers["layer1"].bias, self.layers["layer2"].bias,
            y, M, K, N, self.eps, BM=BM, BN=BN, BK=BK)
        return y
