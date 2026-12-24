import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_ne_kernel(X, OUT, scalar_val, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    r6 = tl.minimum(tl.maximum(x, 0.0), 6.0)  # ReLU6: clamp(x, 0, 6)
    ne = r6 != scalar_val.to(r6.dtype)
    tl.store(OUT + block_off, ne, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        nprog = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _relu6_ne_kernel[(nprog,)](x, out, float(self.in_features), n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
