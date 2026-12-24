import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, Bias, Out,
                     n_cols,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = X + pid * n_cols

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for start in range(0, n_cols, BLOCK_SIZE):
        col = start + offs
        m = col < n_cols
        v = tl.load(base + col, mask=m, other=0.0)
        acc = tl.maximum(acc, (v != 0.0).to(tl.int32))

    anyv = tl.max(acc, axis=0)
    bval = tl.load(Bias)
    y = anyv.to(tl.float32) + bval
    # GELU tanh-approximation (matches NPU nn.GELU)
    # tanh(x) computed via exp to avoid tl.tanh (absent on this build)
    c = 0.7978845608028654
    inner = c * (y + 0.044715 * y * y * y)
    t = tl.exp(-2.0 * inner)
    tanh_inner = (1.0 - t) / (1.0 + t)
    gelu = 0.5 * y * (1.0 + tanh_inner)
    tl.store(Out + pid, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch_size = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty((batch_size, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n_cols))
        _any_gelu_kernel[(batch_size,)](
            x, self.bias, out,
            n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
