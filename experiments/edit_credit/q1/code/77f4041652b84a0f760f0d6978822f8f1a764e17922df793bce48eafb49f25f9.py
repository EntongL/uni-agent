import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def scalar_mul_kernel(in_ptr, out_ptr, scalar, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        mask = offset + tl.arange(0, BLOCK_SIZE) < n_elements
        x = tl.load(in_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
        y = x * scalar
        tl.store(out_ptr + offset + tl.arange(0, BLOCK_SIZE), y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, A, s):
        source = A.contiguous()
        output = torch.empty_like(source)
        n_elements = source.numel()
        grid = (256,)
        scalar_mul_kernel[grid](source, output, s, n_elements, BLOCK_SIZE=4096)
        return output
