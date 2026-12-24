import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_absdiff_kernel(x_ptr, t_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    tv = tl.load(t_ptr + offs, mask=mask)
    # x = neg(x); diff = x - t = -x - t; abs
    diff = (-xv - tv)
    absd = tl.abs(diff)
    tl.store(out_ptr + offs, absd, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_l1_absdiff_kernel[grid](x, target, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        # L1 loss mean reduction over the absolute-difference tensor
        loss = out.sum().to(x.dtype) / n_elements
        return loss
