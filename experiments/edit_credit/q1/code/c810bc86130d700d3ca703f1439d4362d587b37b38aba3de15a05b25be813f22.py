import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        cond = (x > 0) & (x < 1)
        # logical_and result is bool; cos of float. True -> cos(1.0)? No:
        # reference: x = logical_and(x>0, x<1)  -> bool tensor
        # x = cos(x.float())  -> cos of the bool cast to float
        val = tl.cos(cond.to(tl.float32))
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.view(-1, *self.input_shape)
        flat = x.contiguous().view(-1)
        out = torch.empty_like(flat, dtype=torch.float32)
        n = flat.numel()
        BLOCK = 1024
        grid = (256,)
        _logical_and_cos_kernel[grid](flat, out, n, BLOCK=BLOCK)
        return out.view(x.shape)
