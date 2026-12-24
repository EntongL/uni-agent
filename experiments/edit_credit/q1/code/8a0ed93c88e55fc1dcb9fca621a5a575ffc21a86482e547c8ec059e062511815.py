import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _l1_diff_abs_kernel(x_ptr, t_ptr, out_ptr, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tv = tl.load(t_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # elementwise |neg(x) - target| = |(-x) - t|
    d = tl.abs((-xv) - tv)
    tl.store(out_ptr + offs, d, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x3 = x.reshape(-1)
        t3 = target.reshape(-1)
        total = x3.numel()
        dev = x.device
        out = torch.empty(total, dtype=torch.float32, device=dev)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _l1_diff_abs_kernel[grid](x3, t3, out, total, BLOCK_SIZE=BLOCK_SIZE)
        # F.l1_loss default reduction='mean' -> mean of |neg(x)-target|, fp32 0-dim scalar
        loss = (out.sum().to(torch.float32) / total).reshape(())
        return loss
