import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def hinge_kernel(pred_ptr, target_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    p = tl.load(pred_ptr + offs)
    t = tl.load(target_ptr + offs)
    val = tl.maximum(1.0 - p * t, 0.0)
    tl.store(out_ptr + offs, val)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        pred = predictions.contiguous()
        tgt = targets.contiguous()
        n = pred.numel()
        BLOCK_SIZE = 4096
        grid = (n // BLOCK_SIZE,)
        out = torch.empty_like(pred)
        hinge_kernel[grid](pred, tgt, out, BLOCK_SIZE=BLOCK_SIZE)
        return torch.mean(out)
