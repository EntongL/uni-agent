import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_llm_kernel(
    X, W0, B0, W1, B1, W2, B2, Y,
    BM: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0)
    rk = tl.arange(0, BK)
    rn = tl.arange(0, BM)

    # ---- layer 0: linear (128 -> 64) + layernorm ----
    x0 = tl.load(X + row * BK + rk).to(tl.float32)
    acc = tl.zeros((BM,), dtype=tl.float32)
    for n in range(0, BM):
        w = tl.load(W0 + n * BK + rk).to(tl.float32)
        acc += tl.sum(x0 * w, axis=0) + tl.load(B0 + n)
    mean = tl.sum(acc, axis=0) / BM
    xc = acc - mean
    var = tl.sum(xc * xc, axis=0) / BM
    x1 = (xc * tl.math.rsqrt(var + 1e-5)).to(X.dtype.element_ty)

    # ---- layer 1: linear (64 -> 64) + layernorm ----
    x1f = x1.to(tl.float32)
    y1 = tl.zeros((BM,), dtype=tl.float32)
    for n in range(0, BM):
        w = tl.load(W1 + n * BK + rk).to(tl.float32)
        y1 += tl.sum(x1f * w, axis=0) + tl.load(B1 + n)
    mean = tl.sum(y1, axis=0) / BM
    xc = y1 - mean
    var = tl.sum(xc * xc, axis=0) / BM
    x2 = (xc * tl.math.rsqrt(var + 1e-5)).to(X.dtype.element_ty)

    # ---- layer 2: linear (64 -> 64) + layernorm ----
    x2f = x2.to(tl.float32)
    y2 = tl.zeros((BM,), dtype=tl.float32)
    for n in range(0, BM):
        w = tl.load(W2 + n * BK + rk).to(tl.float32)
        y2 += tl.sum(x2f * w, axis=0) + tl.load(B2 + n)
    mean = tl.sum(y2, axis=0) / BM
    xc = y2 - mean
    var = tl.sum(xc * xc, axis=0) / BM
    out = xc * tl.math.rsqrt(var + 1e-5)

    tl.store(Y + row * BM + rn, out.to(Y.dtype.element_ty))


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
        N2 = l2.weight.shape[0]
        y = torch.empty((M, N2), dtype=x.dtype, device=x.device)
        _fused_llm_kernel[(M,)](
            x,
            l0.weight, l0.bias,
            l1.weight, l1.bias,
            l2.weight, l2.bias,
            y,
            BM=64, BK=64,
        )
        return y
