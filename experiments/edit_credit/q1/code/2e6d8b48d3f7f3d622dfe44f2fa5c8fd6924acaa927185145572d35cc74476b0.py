import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_loss_kernel(x_ptr, target_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Single fused reduction over |x + target|.
    # l1_loss(neg(x), target) = mean(|(-x) - target|) = mean(|x + target|).
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    # Deterministic per-program tile set: tiles start at pid*BLOCK and stride by
    # the total fixed program count, so the whole range(n, num_programs*BLOCK)
    # space is partitioned exactly once across programs.
    for start in range(pid * BLOCK_SIZE, n_elements, tl.num_programs(0) * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < n_elements
        xv = tl.load(x_ptr + offs, mask=m)
        tv = tl.load(target_ptr + offs, mask=m)
        acc += tl.abs(xv + tv)
    local_sum = tl.sum(acc)
    tl.atomic_add(out_ptr, local_sum)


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
        NUM_PROGS = 256
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        _neg_l1_loss_kernel[(NUM_PROGS,)](x, target, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        loss = out / n_elements
        return loss
