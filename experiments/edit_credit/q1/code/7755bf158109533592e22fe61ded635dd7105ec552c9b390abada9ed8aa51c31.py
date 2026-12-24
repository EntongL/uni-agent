import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_loss_kernel(x_ptr, target_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    t = tl.load(target_ptr + offs, mask=mask)
    # l1_loss(neg(x), target) = mean(|(-x) - target|) = mean(|x + target|)
    absval = tl.abs(x + t)
    local_sum = tl.sum(tl.where(mask, absval, 0.0))
    tl.store(out_ptr + pid, local_sum)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        num_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        # partial per-program sums, then torch mean over element count
        partial = torch.empty((num_blocks,), device=x.device, dtype=torch.float32)
        _neg_l1_loss_kernel[(num_blocks,)](x, target, partial, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        total = partial.sum()
        loss = total / n_elements
        return loss
