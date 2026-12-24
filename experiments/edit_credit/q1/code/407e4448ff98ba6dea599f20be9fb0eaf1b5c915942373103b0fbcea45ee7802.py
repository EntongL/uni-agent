import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def hinge_kernel(pred_ptr, target_ptr, out_ptr, n_elements,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n_elements, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0)
        val = tl.maximum(1.0 - p * t, 0.0)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n = pred.numel()
        BLOCK_SIZE = 4096
        grid = (256,)
        out = torch.empty_like(pred)
        hinge_kernel[grid](pred, tgt, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return torch.mean(out)
