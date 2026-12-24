import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(x_ptr, out_ptr, half_dim, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    out_start = pid * BLOCK
    offs = out_start + tl.arange(0, BLOCK)
    mask = offs < total_elements
    # output flat index -> row and col within last dim
    row = offs // half_dim
    col = offs % half_dim
    # input: first half at row*2*half_dim + col, second half at row*2*half_dim + half_dim + col
    a = tl.load(x_ptr + row * 2 * half_dim + col, mask=mask, other=0.0)
    b = tl.load(x_ptr + row * 2 * half_dim + half_dim + col, mask=mask, other=0.0)
    result = a * tl.sigmoid(b)
    result = tl.exp(result)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        half_dim = shape[-1] // 2
        out_shape = list(shape[:-1]) + [half_dim]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total_elements = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(total_elements, BLOCK),)
        _glu_exp_kernel[grid](x, out, half_dim, total_elements, BLOCK=BLOCK)
        return out
