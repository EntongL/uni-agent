import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def relu_kernel(in_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(in_ptr + offs, mask=mask)
        y = tl.maximum(x, 0.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        output = torch.empty_like(source)
        grid = (256,)
        relu_kernel[grid](source, output, source.numel(), BLOCK_SIZE=4096)
        return output
