import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
        e = tl.exp(2.0 * x)
        y = (e - 1.0) / (e + 1.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        output = torch.empty_like(source)
        n_elements = source.numel()
        grid = (256,)
        tanh_kernel[grid](source, output, n_elements, BLOCK_SIZE=1024)
        return output
