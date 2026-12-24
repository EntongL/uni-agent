import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W0, B0, W1, B1, W2, B2, Out, eps,
                  K0: tl.constexpr, H: tl.constexpr, BK0: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0)
    # Layer 0: out = x @ W0.T + B0, then LayerNorm
    ok0 = tl.arange(0, BK0)
    x0 = tl.load(X + m * K0 + ok0, mask=ok0 < K0, other=0.0)
    acc0 = tl.sum(W0[:, None] * x0[None, :], axis=1) + B0
    mean0 = tl.sum(acc0) / H
    c0 = acc0 - mean0
    var0 = tl.sum(c0 * c0) / H
    y0 = c0 * tl.math.rsqrt(var0 + eps)
    tl.store(W1 + m * K0 + ok0, y0.to(W1.dtype.element_ty), mask=ok0 < K0)
    # Layer 1: out = y0 @ W1.T + B1, then LayerNorm
    ok = tl.arange(0, BK)
    y1 = tl.load(W1 + m * K0 + ok, mask=ok < H, other=0.0)
    acc1 = tl.sum(W1[:, None] * y1[None, :], axis=1) + B1
    mean1 = tl.sum(acc1) / H
    c1 = acc1 - mean1
    var1 = tl.sum(c1 * c1) / H
    y1n = c1 * tl.math.rsqrt(var1 + eps)
    tl.store(W2 + m * K0 + ok, y1n.to(W2.dtype.element_ty), mask=ok < H)
    # Layer 2: out = y1n @ W2.T + B2, then LayerNorm
    acc2 = tl.sum(W2[:, None] * y1n[None, :], axis=1) + B2
    mean2 = tl.sum(acc2) / H
    c2 = acc2 - mean2
    var2 = tl.sum(c2 * c2) / H
    y2 = c2 * tl.math.rsqrt(var2 + eps)
    tl.store(Out + m * H + ok, y2.to(Out.dtype.element_ty), mask=ok < H)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.eps = 1e-5
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        K0 = self.layers["layer0"].in_features
        H = self.layers["layer0"].out_features
        M = x.numel() // K0
        x = x.reshape(M, K0).contiguous()
        out = torch.empty((M, H), dtype=x.dtype, device=x.device)
        w0 = self.layers["layer0"].weight
        b0 = self.layers["layer0"].bias
        w1 = self.layers["layer1"].weight
        b1 = self.layers["layer1"].bias
        w2 = self.layers["layer2"].weight
        b2 = self.layers["layer2"].bias
        _fused_kernel[(M,)](x, w0, b0, w1, b1, w2, b2, out, self.eps,
                            K0=K0, H=H, BK0=128, BK=128)
        return out
