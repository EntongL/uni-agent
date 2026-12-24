import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_tanh_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    # gt(x, 0.5) -> bool, promote to float 0/1, then tanh (matches torch.tanh on bool)
    gt_mask = x > 0.5
    sel = tl.where(gt_mask, 1.0, 0.0).to(tl.float32)
    y = tl.math.tanh(sel)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total_elements = x.numel()
        BLOCK_SIZE = 512
        num_programs = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _gt_tanh_kernel[(num_programs,)](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
