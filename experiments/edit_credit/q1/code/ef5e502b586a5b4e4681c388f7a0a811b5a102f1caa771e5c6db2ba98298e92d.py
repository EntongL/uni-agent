import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def hinge_loss_kernel(pred_ptr, target_ptr, out_ptr, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # accumulate the sum of clamp(1 - pred*target, min=0) over this program's tiles
    acc = 0.0
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0)
        val = tl.maximum(1.0 - p * t, 0.0)
        acc += tl.sum(val, axis=0)
    # each program writes its partial sum into a unique slot
    tl.store(out_ptr + pid, acc)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n = pred.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        partial = torch.empty(grid[0], device=pred.device, dtype=pred.dtype)
        hinge_loss_kernel[grid](pred, tgt, partial, n, BLOCK_SIZE=BLOCK_SIZE)
        # mean over all elements
        return torch.sum(partial) / n
