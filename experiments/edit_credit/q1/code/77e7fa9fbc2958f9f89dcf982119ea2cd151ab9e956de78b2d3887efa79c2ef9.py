import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_ge_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.exp(x) - 1.0
    out = (result >= 0.0).to(tl.float32)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _expm1_ge_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
