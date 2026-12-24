import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sign_kernel(
    src_ptr,
    dst_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for _ in range(0, (numel - pid * BLOCK_SIZE - 1) // BLOCK_SIZE + 1):
        mask = offs < numel
        v = tl.load(src_ptr + offs, mask=mask)
        s = tl.where(v > 0, 1, tl.where(v < 0, -1, 0))
        tl.store(dst_ptr + offs, s, mask=mask)
        offs += nprog * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        # F.pad has no `out` kwarg, so materialize a fresh padded tensor.
        padded = F.pad(x, self.value)
        out = torch.empty_like(padded)
        numel = padded.numel()
        BLOCK_SIZE = 1024
        _sign_kernel[(256,)](padded, out, numel, BLOCK_SIZE)
        return out
