import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(logits_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = torch.empty_like(logits)
        n_elements = logits.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _copy_kernel[grid](logits, x, n_elements, BLOCK=BLOCK)
        return x.sum(), x
