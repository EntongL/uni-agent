import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr,
                         total,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    part_sum = tl.sum(val)

    slot = tl.atomic_add(out_ptr, part_sum)
    m = tl.load(mean_ptr)
    res = slot / total + m
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.to(x.dtype)
