import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mlp_ln_kernel(
    X0, W0, B0, W1, B1, W2, B2, Y,
    M, N0, N1, N2, eps,
    K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # ---- layer 0: X0 (M,K0) x W0 (K0,N0) ----
    a0 = X0 + offs_m[:, None] * K0 + offs_k[None, :]
    b0 = W0 + offs_k[:, None] * N0 + offs_n[None, :]
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(K0 // BK):
        acc0 = tl.dot(tl.load(a0).to(tl.float32), tl.load(b0).to(tl.float32), acc0)
        a0 += BK
        b0 += BK * N0
    acc0 += tl.load(B0 + offs_n).to(tl.float32)[None, :]
    mean0 = tl.sum(acc0, axis=1) / N0
    xc0 = acc0 - mean0[:, None]
    var0 = tl.sum(xc0 * xc0, axis=1) / N0
    cur0 = xc0 / tl.sqrt(var0 + eps)[:, None]
    tl.store(X0 + offs_m[:, None] * N0 + offs_n[None, :], cur0.to(X0.dtype.element_ty))

    # ---- layer 1: X0 (M,N0) x W1 (N0,N1) ----
    a1 = X0 + offs_m[:, None] * N0 + offs_n[None, :]
    b1 = W1 + offs_k[:, None] * N1 + offs_n[None, :]
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(K1 // BK):
        acc1 = tl.dot(tl.load(a1).to(tl.float32), tl.load(b1).to(tl.float32), acc1)
        a1 += BK
        b1 += BK * N1
    acc1 += tl.load(B1 + offs_n).to(tl.float32)[None, :]
    mean1 = tl.sum(acc1, axis=1) / N1
    xc1 = acc1 - mean1[:, None]
    var1 = tl.sum(xc1 * xc1, axis=1) / N1
    cur1 = xc1 / tl.sqrt(var1 + eps)[:, None]
    tl.store(X0 + offs_m[:, None] * N1 + offs_n[None, :], cur1.to(X0.dtype.element_ty))

    # ---- layer 2: X0 (M,N1) x W2 (N1,N2) -> Y ----
    a2 = X0 + offs_m[:, None] * N1 + offs_n[None, :]
    b2 = W2 + offs_k[:, None] * N2 + offs_n[None, :]
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(K2 // BK):
        acc2 = tl.dot(tl.load(a2).to(tl.float32), tl.load(b2).to(tl.float32), acc2)
        a2 += BK
        b2 += BK * N2
    acc2 += tl.load(B2 + offs_n).to(tl.float32)[None, :]
    mean2 = tl.sum(acc2, axis=1) / N2
    xc2 = acc2 - mean2[:, None]
    var2 = tl.sum(xc2 * xc2, axis=1) / N2
    cur2 = xc2 / tl.sqrt(var2 + eps)[:, None]
    tl.store(Y + offs_m[:, None] * N2 + offs_n[None, :], cur2.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        l0, l1, l2 = self.layers["layer0"], self.layers["layer1"], self.layers["layer2"]
        M, K0 = x.shape
        N0 = l0.weight.shape[0]
        N1 = l1.weight.shape[0]
        N2 = l2.weight.shape[0]
        x = x.contiguous()
        y = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _mlp_ln_kernel[grid](
            x, l0.weight, l0.bias, l1.weight, l1.bias, l2.weight, l2.bias, y,
            M, N0, N1, N2, self.eps,
            K0=K0, K1=N0, K2=N1,
            BM=BM, BN=BN, BK=BK,
        )
        return y
