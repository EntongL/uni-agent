import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_tanh_kernel(XP, OP, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(XP + offs, mask=mask)
    # torch.gt(x, 0.5) -> bool; PyTorch casts bool to float for tanh:
    # True(1.0) -> tanh(1), False(0.0) -> tanh(0)=0
    gt = x > 0.5
    # map bool -> fp32 {0.0, 1.0}
    xv = gt.to(tl.float32)
    y = tl.math.tanh(xv)
    tl.store(OP + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 512
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gt_tanh_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
