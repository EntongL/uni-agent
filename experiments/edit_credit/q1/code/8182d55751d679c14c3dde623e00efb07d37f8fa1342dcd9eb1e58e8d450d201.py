import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fro_reduce_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """First pass: each program sums a strided slice of x^2 into out_ptr."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        acc += x * x
    total = tl.sum(acc, axis=0)
    tl.store(out_ptr + pid, total)


@triton.jit
def _finalize_kernel(partial_ptr, nprog, BLOCK: tl.constexpr):
    """Sum the per-program partials, then write norm and 1/norm."""
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, nprog, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < nprog
        v = tl.load(partial_ptr + idx, mask=mask, other=0.0)
        acc += v
    total = tl.sum(acc, axis=0)
    norm = tl.sqrt(total)
    tl.store(partial_ptr + nprog, norm)
    tl.store(partial_ptr + nprog + 1, 1.0 / norm)


@triton.jit
def _divide_kernel(x_ptr, out_ptr, partial_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Second pass: out = x / norm using the scalar written by finalize."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    inv = tl.load(partial_ptr + 1)
    for off in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, x * inv, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        src = x.contiguous()
        n = src.numel()
        output = torch.empty_like(src)

        grid = (256,)
        partial = torch.empty(256 + 2, dtype=src.dtype, device=src.device)

        _fro_reduce_kernel[grid](src, partial, n, BLOCK_SIZE=4096)
        _finalize_kernel[(1,)](partial, 256, BLOCK=128)
        _divide_kernel[grid](src, output, partial, n, BLOCK_SIZE=4096)
        return output
