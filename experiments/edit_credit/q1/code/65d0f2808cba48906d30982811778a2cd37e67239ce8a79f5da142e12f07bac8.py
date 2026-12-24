import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def hinge_kernel(pred_ptr, target_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    p = tl.load(pred_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    term = tl.maximum(1.0 - p * t, 0.0)
    tl.store(out_ptr + offs, term, mask=mask)


class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        p = predictions.contiguous()
        t = targets.contiguous()
        n = p.numel()
        out = torch.empty_like(p)
        BLOCK_SIZE = 128
        grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        hinge_kernel[grid](p, t, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return torch.mean(out)
