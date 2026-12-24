import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_copy_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    vals = tl.load(x_ptr + offs, mask=mask)
    # torch.round == numpy round-half-to-even (banker's). Replicate with floor:
    #   even k -> k + 0.5 ; odd k -> k - 0.5
    f = tl.floor(vals)
    fi = f.to(tl.int32)
    odd = (fi % 2) != 0
    bias = tl.where(odd, -0.5, 0.5)
    r = tl.floor(vals + bias)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _round_copy_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
