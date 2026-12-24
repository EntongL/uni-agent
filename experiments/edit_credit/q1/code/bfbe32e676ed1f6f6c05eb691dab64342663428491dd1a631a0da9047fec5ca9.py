import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(x_ptr, out_ptr, NUM_CLASSES: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = r < tl.num_programs(0) * BLOCK_R
    vals = tl.load(x_ptr + r, mask=rmask)
    c = tl.arange(0, BLOCK_C)
    cmask = c < NUM_CLASSES
    m2 = rmask[:, None] & cmask[None, :]
    res = (vals[:, None] == c[None, :]).to(tl.int64)
    off = r[:, None] * NUM_CLASSES + c[None, :]
    tl.store(out_ptr + off, res, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        total = x.numel()
        nc = self.num_classes
        out = torch.empty(tuple(self.input_shape) + (nc,), dtype=torch.int64, device=x.device)
        BLOCK_C = triton.next_power_of_2(nc)
        BLOCK_R = 8
        grid = (triton.cdiv(total, BLOCK_R),)
        _one_hot_kernel[grid](x, out, NUM_CLASSES=nc, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
