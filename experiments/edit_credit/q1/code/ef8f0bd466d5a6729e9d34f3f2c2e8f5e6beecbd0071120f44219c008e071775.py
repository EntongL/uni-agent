import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_cosine_zeros_kernel(out_ptr, total, BLOCK: tl.constexpr):
    # cosine_similarity(|x|, zeros, dim) is 0/0 -> nan for every element.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    tl.store(out_ptr + offs, tl.full([BLOCK], float('nan'), dtype=tl.float32),
             mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _abs_cosine_zeros_kernel[grid](out, total, BLOCK=BLOCK)
        return out
