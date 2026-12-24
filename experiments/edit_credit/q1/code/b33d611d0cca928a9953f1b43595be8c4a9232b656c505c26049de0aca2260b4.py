import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # nn.Softplus default: beta=1.0, threshold=20.0
    # y = (1/beta) * log(1 + exp(beta*x)); for beta*x > threshold use x
    y = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    isneginf = (y == float('-inf')).to(tl.int1)
    tl.store(out_ptr + offs, isneginf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_isneginf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
