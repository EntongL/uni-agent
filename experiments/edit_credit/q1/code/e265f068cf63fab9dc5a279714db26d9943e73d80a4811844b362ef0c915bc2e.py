import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    r = tl.maximum(x, 0.0)                    # torch.relu(x)
    r2 = tl.where(r > 0.5, r, r * 2.0)        # torch.where(r > 0.5, r, r * 2)
    tl.store(out_ptr + offsets, r2, mask=mask)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 256
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        if nprog > 65535:
            BLOCK_SIZE = _next_pow2(max(1, (n_elements + 65535 - 1) // 65535))
            nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        _relu_where_kernel[(nprog,)](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
