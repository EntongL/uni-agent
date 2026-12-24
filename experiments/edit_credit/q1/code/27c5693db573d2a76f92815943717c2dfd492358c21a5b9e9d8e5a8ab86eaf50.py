import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fro_reduce_kernel(x_ptr, partial_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Each program sums a strided slice of x^2 into partial_ptr[pid]."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    total = tl.sum(acc, axis=0)
    tl.store(partial_ptr + pid, total)


@triton.jit
def _divide_kernel(x_ptr, out_ptr, scale_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """out = x * (1 / fro_norm); the scalar is read from scale_ptr."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    scalar = tl.load(scale_ptr)
    for off in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, x * scalar, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        src = x.contiguous()
        n = src.numel()
        output = torch.empty_like(src)

        grid = (256,)
        partial = torch.empty(256, dtype=torch.float32, device=src.device)

        _fro_reduce_kernel[grid](src, partial, n, BLOCK_SIZE=4096)
        norm = torch.sqrt(partial.sum().to(src.dtype))
        scale = (1.0 / norm).to(src.dtype).reshape(1)
        _divide_kernel[grid](src, output, scale, n, BLOCK_SIZE=4096)
        return output
