import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repint_relu_kernel(
    x_ptr, o_ptr,
    R, F, REP,
    BLOCK_SIZE: tl.constexpr,
):
    o_row = tl.program_id(0)
    o_col0 = tl.program_id(1)
    src_row = o_row // REP

    offs = o_col0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cmask = offs < F

    base_x = x_ptr + src_row * F
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    acc = tl.where(cmask, tl.load(base_x + offs, mask=cmask), acc)
    acc = tl.maximum(acc, 0.0)

    base_o = o_ptr + o_row * F
    tl.store(base_o + offs, acc, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        R, F = x.shape
        REP = int(self.repeat_times)
        OR = R * REP

        out = torch.empty((OR, F), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        if F % BLOCK_SIZE != 0:
            BLOCK_SIZE = triton.next_power_of_2(F)
        ncb = (F + BLOCK_SIZE - 1) // BLOCK_SIZE

        _repint_relu_kernel[(OR, ncb)](x, out, R, F, REP, BLOCK_SIZE=BLOCK_SIZE)
        return out
