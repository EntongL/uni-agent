import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    target = tl.maximum(x, 0.0)
    # F.kl_div(input, target) = target * (log(target) - input)
    # target = relu(x); where x <= 0, target = 0 so contribution is 0
    log_target = tl.log(target + 1e-12)
    result = target * (log_target - x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _kl_div_relu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
