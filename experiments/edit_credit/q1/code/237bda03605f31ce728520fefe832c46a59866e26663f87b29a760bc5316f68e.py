import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _frob_sum_sq_kernel(x_ptr, sq_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Phase 1: accumulate sum(x^2) into a single fp32 scalar via atomics."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    tl.atomic_add(sq_ptr, tl.sum(acc, axis=0), sem="acq_rel")


@triton.jit
def _frob_scale_kernel(x_ptr, out_ptr, inv_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Phase 2: out = x * (1/sqrt(sum_sq)) elementwise."""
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
        # Two scratch scalars: [0] = sum_sq, [1] = 1/sqrt(sum_sq)
        scratch = torch.zeros(2, device=source.device, dtype=torch.float32)
        _frob_sum_sq_kernel[grid](source, scratch, n_elements, BLOCK_SIZE=4096)
        total = scratch[0].item()
        scratch[1] = 1.0 / (total ** 0.5)
        _frob_scale_kernel[grid](source, output, scratch + 1, n_elements, BLOCK_SIZE=4096)
        return output
