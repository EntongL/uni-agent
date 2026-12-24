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
                    M, K0, K1, K2, N, eps,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rm_mask = rm < M

    # Layer 0: X (M,K0) @ W0^T (K0,N) + b0, then LayerNorm over N
    acc0 = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K0, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * K0 + rk[None, :], mask=rm_mask[:, None], other=0.0)
        w0 = tl.load(w0_ptr + rn[None, :] * K0 + rk[:, None])
        acc0 = tl.dot(a, w0, acc0)
    b0 = tl.load(b0_ptr + rn)
    x1 = _ln(acc0 + b0[None, :], N, eps)

    # Layer 1: x1 (M,K1) @ W1^T (K1,N) + b1, then LayerNorm over N
    acc1 = tl.zeros((BM, BN), dtype=x1.dtype.element_ty)
    for k in range(0, K1, BK):
        rk = k + tl.arange(0, BK)
        a1 = tl.load(x1 + rm[:, None] * K1 + rk[None, :], mask=rm_mask[:, None], other=0.0)
        w1 = tl.load(w1_ptr + rn[None, :] * K1 + rk[:, None])
        acc1 = tl.dot(a1, w1, acc1)
    b1 = tl.load(b1_ptr + rn)
    x2 = _ln(acc1 + b1[None, :], N, eps)

    # Layer 2: x2 (M,K2) @ W2^T (K2,N) + b2, then LayerNorm over N
    acc2 = tl.zeros((BM, BN), dtype=x2.dtype.element_ty)
    for k in range(0, K2, BK):
        rk = k + tl.arange(0, BK)
        a2 = tl.load(x2 + rm[:, None] * K2 + rk[None, :], mask=rm_mask[:, None], other=0.0)
        w2 = tl.load(w2_ptr + rn[None, :] * K2 + rk[:, None])
        acc2 = tl.dot(a2, w2, acc2)
    b2 = tl.load(b2_ptr + rn)
    y = _ln(acc2 + b2[None, :], N, eps)

    tl.store(y_ptr + rm[:, None] * N + rn[None, :], y, mask=rm_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        M, K0 = x.shape
        N = self.layers["layer0"].weight.shape[0]
        K1 = self.layers["layer1"].weight.shape[1]
        K2 = self.layers["layer2"].weight.shape[1]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 64
        BK = 64
        _gemm_ln_kernel[(triton.cdiv(M, BM),)](
            x,
            self.layers["layer0"].weight, self.layers["layer1"].weight, self.layers["layer2"].weight,
            self.layers["layer0"].bias, self.layers["layer1"].bias, self.layers["layer2"].bias,
            y, M, K0, K1, K2, N, self.eps, BM=BM, BN=BN, BK=BK)
        return y
