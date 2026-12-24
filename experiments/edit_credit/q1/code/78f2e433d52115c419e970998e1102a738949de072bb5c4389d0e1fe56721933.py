import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    X,  # (M, N) input
    Y,  # (M, N) output
    W,  # (N,) weight
    B,  # (N,) bias
    eps,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_N)

    # Pass 1: mean of squares via block load + tl.sum reduction.
    s1 = 0.0
    for off in tl.range(0, N, BLOCK_N):
        x = tl.load(base + off + offs)
        s1 += tl.sum(x * x, axis=0)
    mean = s1 / N

    # Pass 2: variance via block load + tl.sum reduction.
    s2 = 0.0
    for off in tl.range(0, N, BLOCK_N):
        x = tl.load(base + off + offs)
        d = x * x - mean
        s2 += tl.sum(d * d, axis=0)
    var = s2 / N
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 3: write normalized output with affine applied in-kernel.
    for off in tl.range(0, N, BLOCK_N):
        x = tl.load(base + off + offs)
        w = tl.load(W + off + offs)
        b = tl.load(B + off + offs)
        y = (x * x - mean) * rstd * w + b
        tl.store(Y + row * N + off + offs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.register_buffer(
            "weight", torch.ones(in_features, dtype=torch.float32)
        )
        self.register_buffer(
            "bias", torch.zeros(in_features, dtype=torch.float32)
        )

    def forward(self, x):
        y = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _square_layernorm_kernel[(M,)](
            x, y, self.weight, self.bias,
            self.layer_norm_eps, N,
            BLOCK_N=BLOCK_N,
        )
        return y
