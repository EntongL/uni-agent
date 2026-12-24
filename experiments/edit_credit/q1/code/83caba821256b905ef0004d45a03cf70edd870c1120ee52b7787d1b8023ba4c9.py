import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.extra.math as tlmath


@triton.jit
def _mean_softmax_dim1_kernel(
    x_ptr, out_ptr,
    batch, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one (batch, height, width) slice.
    # dim1 (C) is the reduction/softmax axis.
    # Use tl.math elementwise ops on the scalar pid so every derived index
    # stays a scalar (not a 1-element vector), which tl.load requires.
    pid = tl.program_id(0).to(tl.int64)
    HW = (H * W).to(tl.int64)
    b = tl.math.floor_divide_int64(pid, HW)
    hw_id = tl.math.fmod_int64(pid, HW)
    h = tl.math.floor_divide_int64(hw_id, W.to(tl.int64))
    w = tl.math.fmod_int64(hw_id, W.to(tl.int64))

    base = ((b * C) * H + h) * W + w

    offs_c = tl.arange(0, BLOCK_SIZE)
    mask = offs_c < C
    x_ptrs = base + offs_c.to(tl.int64) * HW
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # torch.mean over dim=1 (C), keepdim
    denom = tl.sum(tl.where(mask, 1.0, 0.0), axis=0)
    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / denom

    # F.softmax over dim=1 (C). For a length-1 axis this is identically 1.0;
    # the max-subtraction keeps it numerically stable for general C as well.
    xmax = tl.max(tl.where(mask, x, float('-inf')), axis=0)
    e = tl.exp(mean - xmax)
    denom_e = tl.sum(tl.where(mask, e, 0.0), axis=0)
    sm = e / denom_e

    out_base = (b * H + h) * W + w
    out_ptrs = out_base + offs_c.to(tl.int64) * HW
    tl.store(out_ptrs, sm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        out = torch.empty((batch, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, C))
        _mean_softmax_dim1_kernel[(batch * H * W,)](
            x, out, batch, C, H, W, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
