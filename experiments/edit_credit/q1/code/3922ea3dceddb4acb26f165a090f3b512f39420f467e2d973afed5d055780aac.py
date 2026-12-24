import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    ac = tl.math.acos(x)
    # sigmoid(ac) = 1 / (1 + exp(-ac)) ; fp32 exp path avoids exp2/log2e fp64 cast trap
    res = 1.0 / (1.0 + tl.exp(-ac))
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_in = x.contiguous()
        y = torch.empty_like(x_in, dtype=torch.float32)
        n_elements = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_acos_kernel[grid](x_in, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
