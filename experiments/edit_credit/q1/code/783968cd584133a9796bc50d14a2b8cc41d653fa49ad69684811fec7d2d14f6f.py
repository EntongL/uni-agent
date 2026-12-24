import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_softplus_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = pid * BLOCK_SIZE
    for _ in range(0, tl.cdiv(n_elem, npg * BLOCK_SIZE)):
        idx = offs + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elem
        x = tl.load(x_ptr + idx, mask=mask)
        # ReLU6: clamp(x, 0, 6)
        x = tl.maximum(x, 0.0)
        x = tl.minimum(x, 6.0)
        # softplus: log1p(exp(x)) = log(exp(x) + 1)
        y = tl.log(tl.exp(x) + 1.0)
        tl.store(out_ptr + idx, y, mask=mask)
        offs += npg * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _relu6_softplus_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
