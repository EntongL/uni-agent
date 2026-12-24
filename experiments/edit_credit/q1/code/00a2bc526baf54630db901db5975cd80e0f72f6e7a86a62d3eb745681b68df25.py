import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def hinge_kernel(pred_ptr, target_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    count = 0
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0)
        term = tl.maximum(1.0 - p * t, 0.0)
        total += term
        count += tl.sum(mask.to(tl.int32))
    total_sum = tl.sum(total)
    denom = tl.where(count > 0, count, 1)
    out = total_sum / denom
    tl.store(out_ptr, out)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        p = predictions.contiguous()
        t = targets.contiguous()
        n = p.numel()
        out = torch.empty((), device=p.device, dtype=torch.float32)
        BLOCK_SIZE = 4096
        grid = (256,)
        hinge_kernel[grid](p, t, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
