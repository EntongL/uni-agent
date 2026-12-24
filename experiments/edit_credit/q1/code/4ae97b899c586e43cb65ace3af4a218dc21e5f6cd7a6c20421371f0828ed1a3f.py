import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # inf detection without tl.isinf: inf==inf True and inf*2==inf True;
    # finite values have x*2 != x; NaN has x==x False.
    is_inf = ((x == x) & (x * 2.0 == x))
    val = tl.where(is_inf, 1.0, 0.0).to(tl.float32)
    val = tl.maximum(val, 0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _isinf_relu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
