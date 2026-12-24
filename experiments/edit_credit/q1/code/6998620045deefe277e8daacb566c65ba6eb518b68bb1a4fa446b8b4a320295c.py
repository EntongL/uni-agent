import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        mask = offset + tl.arange(0, BLOCK_SIZE) < n_elements
        x = tl.load(x_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
        y = 1.0 / (1.0 + tl.exp(-x))
        tl.store(out_ptr + offset + tl.arange(0, BLOCK_SIZE), y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        output = torch.empty_like(source)
        n_elements = source.numel()
        grid = (256,)
        sigmoid_kernel[grid](source, output, n_elements, BLOCK_SIZE=1024)
        return output
