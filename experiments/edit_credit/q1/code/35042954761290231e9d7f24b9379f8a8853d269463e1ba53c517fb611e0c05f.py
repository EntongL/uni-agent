import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, y_ptr, N, cond, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x > cond, x, cond)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _roll_kernel(y_ptr, out_ptr, N, HW, sh0, sh1, BLOCK: tl.constexpr):
    # y is a contiguous (N, H, W) tensor, HW = H*W.
    # out[i] = y[(i - sh0*HW - sh1) mod N]   (roll by (sh0, sh1) on dims (0,1))
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    src = (offs - sh0 * HW - sh1) % N
    val = tl.load(y_ptr + src, mask=mask, other=0.0)
    # guard: only the boundary elements (src < offs) may be OOB; masked load
    # already yields 0 there, but keep the gather value explicit via where.
    val = tl.where(mask, val, 0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        out = torch.empty_like(x)
        N = x.numel()
        N0, H, W = x.shape
        HW = H * W
        cond = self.condition_tensor.item()
        sh0 = int(self.shift[0]) % N0
        sh1 = int(self.shift[1]) % H

        BW = 1024
        grid = (triton.cdiv(N, BW),)
        _where_kernel[grid](x, y, N, cond, BLOCK=BW)
        _roll_kernel[grid](y, out, N, HW, sh0, sh1, BLOCK=BW)
        return out
