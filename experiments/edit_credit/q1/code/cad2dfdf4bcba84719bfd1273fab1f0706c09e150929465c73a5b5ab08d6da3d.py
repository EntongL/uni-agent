import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fill_zero_kernel(out_ptr, total, BLOCK: tl.constexpr):
    # cosine_similarity(|x|, zeros, dim) = dot / (norm_x * 0 + eps) = 0 / eps = 0
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    tl.store(out_ptr + offs, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        out_shape = list(shape)
        out_shape[self.dim] = 1
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _fill_zero_kernel[grid](out, total, BLOCK=BLOCK)
        return out
