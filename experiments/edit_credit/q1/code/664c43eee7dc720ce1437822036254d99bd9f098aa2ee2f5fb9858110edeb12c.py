import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def partial_sum_kernel(pred_ptr, target_ptr, partial_ptr, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = 0.0
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0)
        val = tl.maximum(1.0 - p * t, 0.0)
        acc += tl.sum(val, axis=0)
    tl.store(partial_ptr + pid, acc)


@triton.jit
def reduce_kernel(partial_ptr, out_ptr, n_partial, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_partial
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n = pred.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        partial = torch.empty(grid[0], device=pred.device, dtype=pred.dtype)
        partial_sum_kernel[grid](pred, tgt, partial, n, BLOCK_SIZE=BLOCK_SIZE)
        total = torch.empty(1, device=pred.device, dtype=pred.dtype)
        reduce_kernel[(1,)](partial, total, grid[0], BLOCK_SIZE=1024)
        return total / n
