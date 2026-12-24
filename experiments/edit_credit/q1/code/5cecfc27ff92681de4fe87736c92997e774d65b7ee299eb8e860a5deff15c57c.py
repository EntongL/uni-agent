import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _frob_norm_kernel(x_ptr, partial_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    tl.store(partial_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def _frob_div_kernel(x_ptr, out_ptr, norm_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    norm = tl.load(norm_ptr)
    inv = 1.0 / norm
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = (x.to(tl.float32) * inv).to(x.dtype)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        output = torch.empty_like(source)
        n_elements = source.numel()
        grid = (256,)
        partial = torch.empty(256, device=source.device, dtype=torch.float32)
        _frob_norm_kernel[grid](source, partial, n_elements, BLOCK_SIZE=4096)
        norm = torch.sqrt(torch.sum(partial))
        _frob_div_kernel[grid](source, output, norm, n_elements, BLOCK_SIZE=4096)
        return output
