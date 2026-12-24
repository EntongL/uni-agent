import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(x_ptr, c_ptr, out_ptr,
                  n,
                  BLOCK_SIZE: tl.constexpr):
    # Elementwise where-clamp over a contiguous flattened tensor:
    #   out[t] = max(x[t], c)   (matches torch.where(x > c, x, c))
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    c = tl.load(c_ptr)
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.where(x > c, x, c)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        c = self.condition_tensor
        s0 = self.shift[0]
        s1 = self.shift[1]
        n = x.numel()
        BS = 1024
        grid = (triton.cdiv(n, BS),)
        clamped = torch.empty_like(x)
        _clamp_kernel[grid](x, c, clamped, n, BLOCK_SIZE=BS)
        # Roll dims (0,1) exactly like the reference.
        return torch.roll(clamped, shifts=(s0, s1), dims=(0, 1))
