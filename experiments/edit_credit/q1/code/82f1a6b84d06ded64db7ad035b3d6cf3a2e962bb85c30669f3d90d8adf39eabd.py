import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_fwd_kernel(x_ptr, w_ptr, out_ptr,
                       n_elem, n_c,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    c = (offs // n_c) % n_c
    w = tl.load(w_ptr + c, mask=mask, other=0.0).to(x_ptr.dtype.element_ty)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + offs, y, mask=mask)


def _apply_prelu(x, w):
    n_c = w.shape[0]
    n_elem = x.numel()
    out = torch.empty_like(x)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
    _prelu_fwd_kernel[grid](x, w, out, n_elem, n_c, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = _apply_prelu(x, self.prelu1.weight)
        x = _apply_prelu(x, self.prelu2.weight)
        return x
