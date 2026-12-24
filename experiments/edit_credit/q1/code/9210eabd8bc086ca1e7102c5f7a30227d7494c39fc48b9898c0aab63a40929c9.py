import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kernel(in_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(in_ptr + idx, mask=mask)
        y = 1.0 / (1.0 + tl.exp(-x))
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        output = torch.empty_like(source)
        grid = (256,)
        _sigmoid_kernel[grid](source, output, source.numel(), BLOCK_SIZE=4096)
        return output
