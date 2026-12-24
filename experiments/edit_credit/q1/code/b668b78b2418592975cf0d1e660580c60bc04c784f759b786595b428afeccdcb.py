import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_loss_kernel(x_ptr, t_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    t = tl.load(t_ptr + offs, mask=mask)
    s = tl.sum(tl.abs(x + t), 0)
    tl.atomic_add(out_ptr, s)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _neg_l1_loss_kernel[grid](x, target, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out / total


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
