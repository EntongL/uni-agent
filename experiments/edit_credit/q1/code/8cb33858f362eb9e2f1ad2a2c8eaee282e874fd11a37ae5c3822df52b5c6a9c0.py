import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _frob_partial_kernel(x_ptr, part_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Phase 1: each program accumulates sum(x^2) over its strided tiles and
    stores one fp32 partial sum (no atomics)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    tl.store(part_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def _frob_reduce_kernel(part_ptr, inv_ptr, nprog, BLOCK_SIZE: tl.constexpr):
    """Phase 2: reduce the nprog partials into one total and write 1/sqrt(total)."""
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, nprog, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < nprog
        v = tl.load(part_ptr + offs, mask=mask, other=0.0)
        acc += v
    total = tl.sum(acc, axis=0)
    tl.store(inv_ptr, 1.0 / tl.sqrt(total))


@triton.jit
def _frob_scale_kernel(x_ptr, out_ptr, inv_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Phase 3: out = x * (1/sqrt(sum_sq)) elementwise."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    inv = tl.load(inv_ptr)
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
        # scratch[0:256] = per-program partial sums, scratch[256] = 1/sqrt(total)
        scratch = torch.empty(257, device=source.device, dtype=torch.float32)
        _frob_partial_kernel[grid](source, scratch, n_elements, BLOCK_SIZE=4096)
        _frob_reduce_kernel[(1,)](scratch, scratch + 256, 256, BLOCK_SIZE=256)
        _frob_scale_kernel[grid](source, output, scratch + 256, n_elements, BLOCK_SIZE=4096)
        return output
