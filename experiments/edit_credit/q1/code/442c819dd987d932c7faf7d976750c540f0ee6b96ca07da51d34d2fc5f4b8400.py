import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_tanh_kernel(XP, OP, total_elems, THRESH, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(XP + offs, mask=mask)
    gt = x > THRESH
    # gt is bool; cast to fp32 so True=1.0, False=0.0, then tanh matches torch.tanh(bool)
    gb = gt.to(tl.float32)
    y = tl.math.tanh(gb)
    tl.store(OP + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        # grid covers all elements; each program handles one BLOCK_SIZE tile of the flat buffer
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _gt_tanh_kernel[grid](x, out, total_elems, 0.5, BLOCK_SIZE=BLOCK_SIZE)
        return out
