import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    target = tl.maximum(x, 0.0)
    # F.kl_div(input, target) elementwise = target * (log(target) - input)
    log_target = tl.log(target + 1e-12)
    result = target * (log_target - x)
    total = tl.sum(result, axis=0)
    tl.atomic_add(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elements = x.numel()
        BLOCK = 1024
        n_blocks = triton.cdiv(n_elements, BLOCK)
        out = torch.zeros(1, device=x.device, dtype=torch.float32)
        _kl_div_relu_kernel[(n_blocks,)](x, out, n_elements, BLOCK=BLOCK)
        out = out / n_elements
        return out
