import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_llm_kernel(
    X, W0, B0, W1, B1, W2, B2, Y,
    K0, K1, K2, N0, N1, N2,
    BM: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0)
    rk = tl.arange(0, BK)
    cols = tl.arange(0, BK)

    # ---- layer 0: linear (K0 -> N0) ----
    x0 = tl.load(X + row * K0 + rk, mask=rk < K0, other=0.0).to(tl.float32)
    acc = tl.zeros((N0,), dtype=tl.float32)
    for n in range(0, N0):
        w = tl.load(W0 + n * K0 + rk, mask=rk < K0, other=0.0).to(tl.float32)
        acc += tl.sum(x0 * w, axis=0) + tl.load(B0 + n)
    # layer norm over N0
    mean = tl.sum(acc, axis=0) / N0
    xc = acc - mean
    var = tl.sum(xc * xc, axis=0) / N0
    x1 = (xc * tl.math.rsqrt(var + 1e-5)).to(X.dtype.element_ty)

    # ---- layer 1: linear (K1 -> N1) ----
    y1 = tl.zeros((N1,), dtype=tl.float32)
    for n in range(0, N1):
        w = tl.load(W1 + n * K1 + cols, mask=cols < K1, other=0.0).to(tl.float32)
        y1 += tl.sum(x1.to(tl.float32) * w, axis=0) + tl.load(B1 + n)
    mean = tl.sum(y1, axis=0) / N1
    xc = y1 - mean
    var = tl.sum(xc * xc, axis=0) / N1
    x2 = (xc * tl.math.rsqrt(var + 1e-5)).to(X.dtype.element_ty)

    # ---- layer 2: linear (K2 -> N2) ----
    y2 = tl.zeros((N2,), dtype=tl.float32)
    for n in range(0, N2):
        w = tl.load(W2 + n * K2 + cols, mask=cols < K2, other=0.0).to(tl.float32)
        y2 += tl.sum(x2.to(tl.float32) * w, axis=0) + tl.load(B2 + n)
    mean = tl.sum(y2, axis=0) / N2
    xc = y2 - mean
    var = tl.sum(xc * xc, axis=0) / N2
    out = xc * tl.math.rsqrt(var + 1e-5)

    tl.store(Y + row * N2 + cols, out.to(Y.dtype.element_ty), mask=cols < N2)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        l0 = self.layers["layer0"]
        l1 = self.layers["layer1"]
        l2 = self.layers["layer2"]
        M = x.shape[0]
        K0 = x.shape[1]
        N0 = l0.weight.shape[0]
        K1 = l0.weight.shape[1]
        N1 = l1.weight.shape[0]
        K2 = l1.weight.shape[1]
        N2 = l2.weight.shape[0]
        y = torch.empty((M, N2), dtype=x.dtype, device=x.device)
        _fused_llm_kernel[(M,)](
            x,
            l0.weight, l0.bias,
            l1.weight, l1.bias,
            l2.weight, l2.bias,
            y,
            K0, K1, K2, N0, N1, N2,
            BM=16, BK=128,
        )
        return y
