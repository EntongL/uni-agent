import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_hardswish_kernel(x_ptr, out_ptr, n_elements,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # softplus(x) = log(1 + exp(x)), computed in a numerically stable form
    x_max = tl.maximum(x, 0.0)
    softplus = x_max + tl.log(1.0 + tl.exp(x - x_max))

    # hardswish with beta = -0.5, gamma = 1/6:  x * relu6(x + 3*beta) / (6*gamma)
    #   = x * relu6(x - 1.5) / 6
    relu6 = tl.minimum(tl.maximum(softplus - 1.5, 0.0), 6.0)
    result = softplus * relu6 / 6.0

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_hardswish_kernel[grid](x, out, n_elements,
                                         BLOCK_SIZE=BLOCK_SIZE)
        return out
