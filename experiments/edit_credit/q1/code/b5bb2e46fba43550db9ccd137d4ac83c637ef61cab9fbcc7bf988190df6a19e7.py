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

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for l in range(3):
        offs_k = tl.arange(0, BK)
        if l == 0:
            Kd = K0
            Nl = N0
            a_ptrs = X0 + offs_m[:, None] * Kd + offs_k[None, :]
            b_ptrs = W0 + offs_k[:, None] * Nl + offs_n[None, :]
            for _ in range(Kd // BK):
                a = tl.load(a_ptrs).to(tl.float32)
                b = tl.load(b_ptrs).to(tl.float32)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK
                b_ptrs += BK * Nl
            bias = tl.load(B0 + offs_n).to(tl.float32)
            cur = acc + bias[None, :]
        elif l == 1:
            Kd = K1
            Nl = N1
            a_ptrs = X0 + offs_m[:, None] * Kd + offs_n[None, :]
            b_ptrs = W1 + offs_k[:, None] * Nl + offs_n[None, :]
            for _ in range(Kd // BK):
                a = tl.load(a_ptrs).to(tl.float32)
                b = tl.load(b_ptrs).to(tl.float32)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK
                b_ptrs += BK * Nl
            bias = tl.load(B1 + offs_n).to(tl.float32)
            cur = acc + bias[None, :]
        else:
            Kd = K2
            Nl = N2
            a_ptrs = X0 + offs_m[:, None] * Kd + offs_n[None, :]
            b_ptrs = W2 + offs_k[:, None] * Nl + offs_n[None, :]
            for _ in range(Kd // BK):
                a = tl.load(a_ptrs).to(tl.float32)
                b = tl.load(b_ptrs).to(tl.float32)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK
                b_ptrs += BK * Nl
            bias = tl.load(B2 + offs_n).to(tl.float32)
            cur = acc + bias[None, :]

        mean = tl.sum(cur, axis=1) / Nl
        xc = cur - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / Nl
        rstd = 1.0 / tl.sqrt(var + eps)
        cur = xc * rstd[:, None]

        y_ptrs = X0 + offs_m[:, None] * Nl + offs_n[None, :]
        tl.store(y_ptrs, cur.to(X0.dtype.element_ty))

    y_ptrs = Y + offs_m[:, None] * N2 + offs_n[None, :]
    tl.store(y_ptrs, cur.to(Y.dtype.element_ty))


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
