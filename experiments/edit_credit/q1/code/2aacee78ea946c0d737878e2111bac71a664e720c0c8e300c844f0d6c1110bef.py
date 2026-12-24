import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_cosine_zeros_kernel(x_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    # cosine_similarity(|x|, zeros, dim=1) with eps=1e-8:
    # dot(|x|, 0) / (|||x||| * ||0|| + eps) = 0 / (0 + 1e-8) = 0
    # So output is all zeros.
    num_progs = tl.num_programs(0)
    for i in range(tl.program_id(0), total_elements, num_progs * BLOCK):
        offset = i + tl.arange(0, BLOCK)
        mask = offset < total_elements
        tl.store(out_ptr + offset, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _abs_cosine_zeros_kernel[grid](x, out, total_elements, BLOCK=BLOCK)
        return out
