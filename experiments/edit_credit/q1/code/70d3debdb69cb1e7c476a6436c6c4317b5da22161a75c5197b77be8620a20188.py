import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_any_kernel(X, Bias, Out,
                     IN_FEATURES,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_in = tl.arange(0, BLOCK_SIZE)
    x_ptr = X + pid * IN_FEATURES + offs_in
    mask = offs_in < IN_FEATURES

    vals = tl.load(x_ptr, mask=mask, other=0.0)
    # torch.any over dim: logical OR of non-zero elements -> 1.0 / 0.0
    any_val = tl.max(tl.where(vals != 0.0, 1.0, 0.0))

    b = tl.load(Bias)
    x = any_val + b

    # GELU (tanh approximation) to match torch.nn.GELU() / F.gelu
    # tanh implemented via exp (no tl.tanh in this build)
    k = 0.7978845608028654
    beta = 0.044715
    inner = k * (x + beta * x * x * x)
    e = tl.exp(-2.0 * inner)
    tanh_inner = (1.0 - e) / (1.0 + e)
    x = 0.5 * x * (1.0 + tanh_inner)

    out_ptr = Out + pid
    tl.store(out_ptr, x)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))
        self.in_features = in_features

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(self.in_features)
        _gelu_any_kernel[(batch_size,)](
            x, self.bias, out,
            self.in_features,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
