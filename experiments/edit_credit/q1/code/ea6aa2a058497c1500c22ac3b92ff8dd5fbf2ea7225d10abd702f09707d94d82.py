import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(Xp, Yp, N, condition, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each program loops over its strided tiles
    # via tl.num_programs(0) so the whole tensor is covered.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    for off in range(base, N, nprog * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(Xp + offs, mask=mask)
        y = tl.where(x > condition, x, condition)
        tl.store(Yp + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        # Mirror the reference op order exactly: clamp (torch.where) first,
        # then roll. The clamp is the Triton kernel; the roll is the same
        # torch.roll the reference uses, so indexing is identical.
        cond = float(self.condition_tensor)
        flat = x.reshape(-1)
        N = flat.numel()
        clamped = torch.empty_like(flat)
        BLOCK_SIZE = 1024
        grid = (256,)  # fixed 256 programs, loop tiles via tl.num_programs(0)
        _clamp_kernel[grid](flat, clamped, N, cond, BLOCK_SIZE=BLOCK_SIZE)
        clamped = clamped.reshape(x.shape)
        return torch.roll(clamped, shifts=self.shift, dims=(0, 1))
