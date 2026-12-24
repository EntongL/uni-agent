import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr,
                         C, HW,
                         BLOCK_C: tl.constexpr):
    # One program per (sample, HW-position): load the C-class column,
    # take argmax over C, write the C-element one-hot row.
    # x[n, c, hw] = x_ptr + n*C*HW + c*HW + hw   (same layout for out)
    n = tl.program_id(0)
    hw = tl.program_id(1)
    c = tl.arange(0, BLOCK_C)

    base = n * C * HW + hw
    v = tl.load(x_ptr + base + c * HW)  # [BLOCK_C]
    # DIAGNOSTIC: tanh omitted to isolate tanh-vs-argmax ordering.

    amax = tl.max(v)                     # scalar max over C
    winning = (v == amax).to(tl.int32)   # [BLOCK_C]
    csum = tl.cumsum(winning)            # [BLOCK_C]
    is_first = (csum == 1) & (winning == 1)  # smallest winning class index

    out = tl.where(is_first, 1.0, 0.0)
    tl.store(out_ptr + base + c * HW, out)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, C, H, W), dtype=torch.float32, device=x.device)
        BC = triton.next_power_of_2(C)
        _tanh_one_hot_kernel[(N, HW)](x, out, C, HW, BLOCK_C=BC)
        return out
