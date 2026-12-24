import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_loss_kernel(x_ptr, t_ptr, out_ptr, n_elements, inv_n, BLOCK_SIZE: tl.constexpr):
    # Full operator (neg + l1 mean) computed in Triton. Each program loads its
    # own tile, computes |neg(x)-t|, and atomically accumulates the scaled mean
    # contribution into the scalar output.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    tv = tl.load(t_ptr + offs, mask=mask)
    diff = -xv - tv
    absd = tl.abs(diff)
    partial = tl.sum(absd, axis=0) * inv_n
    tl.atomic_add(out_ptr, partial)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        n_elements = x.numel()
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_l1_loss_kernel[grid](x, target, out, n_elements, 1.0 / n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
