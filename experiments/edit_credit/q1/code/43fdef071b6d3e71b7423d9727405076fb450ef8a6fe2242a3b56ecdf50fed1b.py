import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_mul_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # torch.nn.Softplus() default: beta=1, threshold=20, base=e
    # x = where(x > threshold, x, log1p(exp(x)) / beta)
    threshold = 20.0
    soft = tl.where(x > threshold, x, tl.log(1.0 + tl.exp(x)))

    # x = min(x, 1.0)
    soft = tl.minimum(soft, 1.0)
    # x = x * 0.5
    soft = soft * 0.5
    # x = min(x, 1.0)
    soft = tl.minimum(soft, 1.0)
    # x = x * 2.0
    soft = soft * 2.0

    tl.store(OUT + offsets, soft, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_min_mul_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
