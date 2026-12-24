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
    D: tl.constexpr,
):
    # One program per input row. Fuses:
    #   h0 = LN(Linear0(x)) ; h1 = LN(Linear1(h0)) ; out = LN(Linear2(h1))
    # Shapes are fixed and D is a multiple of the block size, so all loads
    # are unmasked.  h0/h1/out are computed in fp32, stored in X0 dtype.

    row = tl.program_id(0)
    d = tl.arange(0, D)

    x = tl.load(X0 + row * D + d).to(tl.float32)
    w0 = tl.load(W0 + d[:, None] * D + d[None, :]).to(tl.float32)
    h0 = tl.dot(x[:, None], w0)[0, :] + tl.load(B0 + d).to(tl.float32)

    m0 = tl.sum(h0, axis=0) / D
    c0 = h0 - m0
    v0 = tl.sum(c0 * c0, axis=0) / D
    r0 = 1.0 / tl.sqrt(v0 + eps)
    h0 = (c0 * r0).to(X0.dtype.element_ty)

    h0 = h0.to(tl.float32)
    w1 = tl.load(W1 + d[:, None] * D + d[None, :]).to(tl.float32)
    h1 = tl.dot(h0[:, None], w1)[0, :] + tl.load(B1 + d).to(tl.float32)

    m1 = tl.sum(h1, axis=0) / D
    c1 = h1 - m1
    v1 = tl.sum(c1 * c1, axis=0) / D
    r1 = 1.0 / tl.sqrt(v1 + eps)
    h1 = (c1 * r1).to(X0.dtype.element_ty)

    h1 = h1.to(tl.float32)
    w2 = tl.load(W2 + d[:, None] * D + d[None, :]).to(tl.float32)
    out = tl.dot(h1[:, None], w2)[0, :] + tl.load(B2 + d).to(tl.float32)

    m2 = tl.sum(out, axis=0) / D
    c2 = out - m2
    v2 = tl.sum(c2 * c2, axis=0) / D
    r2 = 1.0 / tl.sqrt(v2 + eps)
    out = c2 * r2

    tl.store(OUT + row * D + d, out.to(OUT.dtype.element_ty))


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
        out = torch.empty_like(x)
        eps = 1e-5
        M = x.shape[0]
        D = self.hidden_dim
        _fused_layernorm_stack_kernel[(M,)](
            x,
            self.layers["layer0"].weight, self.layers["layer0"].bias,
            self.layers["layer1"].weight, self.layers["layer1"].bias,
            self.layers["layer2"].weight, self.layers["layer2"].bias,
            out,
            eps,
            D=D,
        )
        return out
