import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(X, W, B, Out, M, N, eps, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    if pid < M:
        row = pid
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = tl.math.rsqrt(var + eps)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
        out = xc * rstd * w + b
        tl.store(Out + row * N + offs, out.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        # Learnable LayerNorm gain/bias attached to each layer as buffers so the
        # parameter set matches the reference (only the Linear weights/biases).
        for name, layer in self.layers.items():
            out_dim = layer.weight.shape[0]
            layer.register_buffer("ln_gain", torch.ones(out_dim))
            layer.register_buffer("ln_bias", torch.zeros(out_dim))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        for layer in self.layers.values():
            x = F.linear(x, layer.weight, layer.bias)
            out = torch.empty_like(x)
            _layer_norm_kernel[(256,)](
                x, layer.ln_gain, layer.ln_bias, out, M, N, 1e-5, BLOCK_N=BLOCK_N
            )
            x = out
        return x
