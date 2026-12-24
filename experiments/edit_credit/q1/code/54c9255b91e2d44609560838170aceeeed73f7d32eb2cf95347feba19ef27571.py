import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X_ptr, OUT_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X_ptr + offs)  # controlled x = 1..BLOCK
    r0 = tl.exp(-2.0 * x)               # raw exp(-2x)
    r1 = 1.0 / (r0 + 1.0)               # reciprocal
    r2 = 2.0 * r1 - 1.0                 # my tanh
    r3 = tl.math.tanh(x)                # tl tanh
    r4 = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))  # tl gelu(x)
    tl.store(OUT_ptr + 0 * BLOCK + offs, r0)
    tl.store(OUT_ptr + 1 * BLOCK + offs, r1)
    tl.store(OUT_ptr + 2 * BLOCK + offs, r2)
    tl.store(OUT_ptr + 3 * BLOCK + offs, r3)
    tl.store(OUT_ptr + 4 * BLOCK + offs, r4)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        B = 128
        xs = torch.arange(1, B + 1, dtype=torch.float32, device=x.device)
        out = torch.empty(5, B, dtype=torch.float32, device=x.device)
        _probe_kernel[(1,)](xs, out, BLOCK=B)
        return out
