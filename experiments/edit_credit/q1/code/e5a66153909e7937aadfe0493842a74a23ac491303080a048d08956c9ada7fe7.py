import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X_PTR, OUT_PTR, n_elements,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    # softplus(x) = ln(1 + exp(x)), stable form: for x > 20 use x, else log(1+exp(x))
    e = tl.exp(x)
    y = tl.log(1.0 + e)
    # numerically stable: where x large, softplus ~ x
    y = tl.where(x > 20.0, x, y)
    tl.store(OUT_PTR + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.detach(x)
        out = torch.empty_like(x)
        x_shape = x.shape
        x_contig = x.contiguous()
        out_contig = out.contiguous()
        n_elements = x_contig.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_kernel[grid](x_contig, out_contig, n_elements,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out_contig.view(x_shape)
