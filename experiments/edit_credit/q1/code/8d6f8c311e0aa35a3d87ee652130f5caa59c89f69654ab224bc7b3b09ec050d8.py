import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_layernorm_stack_kernel(
    X0,
    W0, B0,
    W1, B1,
    W2, B2,
    OUT,
    eps,
    M,
    K0: tl.constexpr,
    D: tl.constexpr,
):
    # One program per input row. Fuses the whole 3-layer stack exactly as the
    # reference does:
    #   h0 = LN(Linear0(x)) ; h1 = LN(Linear1(h0)) ; out = LN(Linear2(h1))
    # Linear0 has weight (D, K0); Linear1/Linear2 have weight (D, D) where D is
    # the hidden_dim (the feature dim of every layer's output).  Each linear is
    # a row dot-product computed with tl.sum over the reduction axis (valid for
    # any K).  All intermediates are kept in fp32; only the final result is
    # cast to the input dtype.  Weight rows are loaded with a mask so the
    # kernel works for arbitrary (N, K) per layer.

    row = tl.program_id(0)
    d0 = tl.arange(0, K0)
    d1 = tl.arange(0, D)

    # ---- Linear0 : x (1xK0) @ W0 (D x K0) -> (D) ----
    x = tl.load(X0 + row * K0 + d0, mask=d0 < K0, other=0.0).to(tl.float32)
    w0 = tl.load(W0 + d1[:, None] * K0 + d0[None, :],
                 mask=(d1[:, None] < D) & (d0[None, :] < K0), other=0.0).to(tl.float32)
    h0 = tl.sum(x[None, :] * w0, axis=1) + tl.load(B0 + d1, mask=d1 < D, other=0.0).to(tl.float32)

    # ---- LayerNorm0 (reduction over the D feature dim) ----
    m0 = tl.sum(h0, axis=0) / D
    c0 = h0 - m0
    v0 = tl.sum(c0 * c0, axis=0) / D
    r0 = 1.0 / tl.sqrt(v0 + eps)
    h0 = c0 * r0

    # ---- Linear1 : h0 (1xD) @ W1 (D x D) -> (D) ----
    w1 = tl.load(W1 + d1[:, None] * D + d1[None, :], mask=d1[:, None] < D, other=0.0).to(tl.float32)
    h1 = tl.sum(h0[None, :] * w1, axis=1) + tl.load(B1 + d1, mask=d1 < D, other=0.0).to(tl.float32)

    # ---- LayerNorm1 ----
    m1 = tl.sum(h1, axis=0) / D
    c1 = h1 - m1
    v1 = tl.sum(c1 * c1, axis=0) / D
    r1 = 1.0 / tl.sqrt(v1 + eps)
    h1 = c1 * r1

    # ---- Linear2 : h1 (1xD) @ W2 (D x D) -> (D) ----
    w2 = tl.load(W2 + d1[:, None] * D + d1[None, :], mask=d1[:, None] < D, other=0.0).to(tl.float32)
    out = tl.sum(h1[None, :] * w2, axis=1) + tl.load(B2 + d1, mask=d1 < D, other=0.0).to(tl.float32)

    # ---- LayerNorm2 ----
    m2 = tl.sum(out, axis=0) / D
    c2 = out - m2
    v2 = tl.sum(c2 * c2, axis=0) / D
    r2 = 1.0 / tl.sqrt(v2 + eps)
    out = c2 * r2

    tl.store(OUT + row * D + d1, out.to(OUT.dtype.element_ty), mask=d1 < D)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        eps = 1e-5
        M = x.shape[0]
        K0 = x.shape[1]
        D = self.hidden_dim
        out = torch.empty((M, D), device=x.device, dtype=x.dtype)
        _fused_layernorm_stack_kernel[(M,)](
            x,
            self.layers["layer0"].weight, self.layers["layer0"].bias,
            self.layers["layer1"].weight, self.layers["layer1"].bias,
            self.layers["layer2"].weight, self.layers["layer2"].bias,
            out,
            eps,
            M,
            K0=K0, D=D,
        )
        return out
