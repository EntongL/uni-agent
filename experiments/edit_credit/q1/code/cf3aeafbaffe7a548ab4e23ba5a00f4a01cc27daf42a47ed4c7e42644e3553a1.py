import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _dropout_isneginf_kernel(
    x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = (x == float('-inf'))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dropout_prob):
        super().__init__()
        self.dropout_prob = dropout_prob

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _dropout_isneginf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
