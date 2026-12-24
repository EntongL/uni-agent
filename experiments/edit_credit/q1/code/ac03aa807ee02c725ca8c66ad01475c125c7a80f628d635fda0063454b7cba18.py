import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(
    x_ptr,
    t_ptr,
    loss_ptr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(x_ptr + offs, mask=mask)
    t = tl.load(t_ptr + offs, mask=mask)
    neg_x = -x
    d = tl.abs(neg_x - t)
    d = tl.where(mask, d, 0.0)
    s = tl.sum(d, axis=0)
    tl.atomic_add(loss_ptr, s)


def _numel(t):
    n = 1
    for d in t.shape:
        n *= d
    return n


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        dev = x.device
        total = _numel(x)
        loss_acc = torch.zeros(1, dtype=torch.float32, device=dev)

        x = x.contiguous()
        target = target.contiguous()

        BLOCK_SIZE = 1024
        nprog = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        _neg_l1_kernel[(nprog,)](x, target, loss_acc, total, BLOCK_SIZE=BLOCK_SIZE)

        mean = loss_acc[0] / total
        loss = torch.sum(mean)
        return loss
