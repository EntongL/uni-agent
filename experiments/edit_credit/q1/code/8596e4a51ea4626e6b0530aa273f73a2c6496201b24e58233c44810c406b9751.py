import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mlp_ln_kernel(
    X0, W0, B0, W1, B1, W2, B2, Y,
    M, K0, N0, K1, N1, K2, N2, eps,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for l in tl.static_range(3):
        offs_n = pid_n * BN + tl.arange(0, BN)
        if l == 0:
            offs_k = tl.arange(0, BK)
            a_ptrs = X0 + offs_m[:, None] * K0 + offs_k[None, :]
            b_ptrs = W0 + offs_k[:, None] * N0 + offs_n[None, :]
            for _ in tl.static_range(K0 // BK):
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                b = tl.load(b_ptrs).to(tl.float32)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK
                b_ptrs += BK * N0
            bias = tl.load(B0 + offs_n).to(tl.float32)
            cur = acc + bias[None, :]
        elif l == 1:
            offs_k = tl.arange(0, BK)
            a_ptrs = X0 + offs_m[:, None] * K1 + offs_n[None, :]
            b_ptrs = W1 + offs_k[:, None] * N1 + offs_n[None, :]
            for _ in tl.static_range(K1 // BK):
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                b = tl.load(b_ptrs).to(tl.float32)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK
                b_ptrs += BK * N1
            bias = tl.load(B1 + offs_n).to(tl.float32)
            cur = acc + bias[None, :]
        else:
            offs_k = tl.arange(0, BK)
            a_ptrs = X0 + offs_m[:, None] * K2 + offs_n[None, :]
            b_ptrs = W2 + offs_k[:, None] * N2 + offs_n[None, :]
            for _ in tl.static_range(K2 // BK):
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                b = tl.load(b_ptrs).to(tl.float32)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK
                b_ptrs += BK * N2
            bias = tl.load(B2 + offs_n).to(tl.float32)
            cur = acc + bias[None, :]

        # layer norm over the full N of this layer
        if l == 0:
            Nl = N0
        elif l == 1:
            Nl = N1
        else:
            Nl = N2
        mean = tl.sum(cur, axis=1) / Nl
        xc = cur - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / Nl
        rstd = 1.0 / tl.sqrt(var + eps)
        cur = xc * rstd[:, None]

        # write layer-l result into X0 (row stride = Nl) for the next layer
        y_ptrs = X0 + offs_m[:, None] * Nl + offs_n[None, :]
        tl.store(y_ptrs, cur.to(X0.dtype.element_ty), mask=m_mask[:, None])

    # final layer output goes to Y (row stride = N2)
    y_ptrs = Y + offs_m[:, None] * N2 + offs_n[None, :]
    tl.store(y_ptrs, cur.to(Y.dtype.element_ty), mask=m_mask[:, None])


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
            M, K0, N0, N0, N1, N1, N2, self.eps,
            BM=BM, BN=BN, BK=BK,
        )
        return y
