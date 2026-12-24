import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(X, W, B, Y, N, eps, BLOCK: tl.constexpr):
    # Fused layer norm (fp32): out = (x - mean) / sqrt(var + eps) * w + b
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, x, 0.0)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.eps = 1e-5
        # Mirror the reference's named nn.Linear layers so a shared state_dict
        # (layers.layer{i}.weight / .bias) aligns exactly with the reference.
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.register_buffer("ln_w", torch.ones(hidden_dim))
        self.register_buffer("ln_b", torch.zeros(hidden_dim))

    def forward(self, x):
        outs = []
        x = x.contiguous()
        M = x.shape[0]
        n = self.hidden_dim
        BLOCK = triton.next_power_of_2(n)
        for layer in self.layers.values():
            y = layer(x)
            z = torch.empty_like(y)
            _ln_kernel[(M,)](y, self.ln_w, self.ln_b, z, n, self.eps, BLOCK=BLOCK)
            outs.append(z)
            x = z
        return outs
