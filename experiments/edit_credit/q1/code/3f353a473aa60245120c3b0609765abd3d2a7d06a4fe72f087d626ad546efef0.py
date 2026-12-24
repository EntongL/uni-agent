import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(x_ptr, out_ptr, in_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * in_features

    # Loop over the row in tiles, tracking the running minimum.
    x_min = tl.full((), float("inf"), dtype=tl.float32)
    for start in range(0, in_features, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < in_features
        vals = tl.load(x_base + offs, mask=mask, other=float("inf"))
        x_min = tl.minimum(x_min, tl.min(vals, axis=0))

    # Stable sigmoid via the standard stable formulation.
    z = x_min
    pos = z >= 0
    sig = tl.where(pos,
                   1.0 / (1.0 + tl.exp(-z)),
                   tl.exp(z) / (1.0 + tl.exp(z)))

    tl.store(out_ptr + row, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        rows = x.shape[0]
        out = torch.empty((rows,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _min_sigmoid_kernel[(rows,)](x, out, self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
