import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def kernel(in_ptr, out_ptr, scalar, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        a = tl.load(in_ptr + idx, mask=mask)
        c = a * scalar
        tl.store(out_ptr + idx, c, mask=mask)


class ModelNew(nn.Module):
    def forward(self, A, s):
        source = A.contiguous()
        output = torch.empty_like(source)
        grid = (256,)
        kernel[grid](source, output, s, source.numel(), BLOCK_SIZE=4096)
        return output
