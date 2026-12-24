import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-channel tanh(x) then PReLU on an NCHW activation tensor.
# PReLU with per-channel affine weight a_c: y = x if x > 0 else a_c * x.
#
# Layout: one program per (channel c, spatial slab) -> grid = C * NUM_SLABS.
# Each program covers a contiguous spatial slab [slab*SP : slab*SP+SP) of one
# channel, flattened to a 1D offset range and processed in one 2D tile
# [SP, BLOCK]. When SP divides HW exactly (no tail), SP and BLOCK are powers
# of two so no mask is needed and every address is valid. When HW is not a
# multiple of SP, the last slab is masked.

@triton.jit
def _tanh_prelu_slab(x_ptr, a_ptr, y_ptr,
                     HW,
                     NUM_SLABS: tl.constexpr,
                     SP: tl.constexpr,
                     BLOCK: tl.constexpr,
                     TAIL_MASK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // NUM_SLABS
    slab = pid % NUM_SLABS
    offs_sp = tl.arange(0, SP)
    offs_b = tl.arange(0, BLOCK)
    base = c * HW + slab * SP
    addr = base + offs_sp[:, None] + offs_b[None, :]
    if TAIL_MASK:
        mask = (slab * SP + offs_sp[:, None]) < HW
        x_2d = tl.load(x_ptr + addr, mask=mask, other=0.0)
        x_2d = tl.math.tanh(x_2d)
        a_c = tl.load(a_ptr + c)
        y_2d = tl.where(x_2d > 0.0, x_2d, a_c * x_2d)
        tl.store(y_ptr + addr, y_2d, mask=mask)
    else:
        x_2d = tl.load(x_ptr + addr)
        x_2d = tl.math.tanh(x_2d)
        a_c = tl.load(a_ptr + c)
        y_2d = tl.where(x_2d > 0.0, x_2d, a_c * x_2d)
        tl.store(y_ptr + addr, y_2d)


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def _plan(HW):
    # SP = largest power of two <= HW, capped at 4096 for register sanity.
    sp = 1
    while sp * 2 <= HW and sp < 4096:
        sp *= 2
    tail_mask = (HW % sp) != 0
    num_slabs = (HW + sp - 1) // sp
    block = triton.next_power_of_2(sp * num_slabs)
    return sp, num_slabs, block, tail_mask


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.prelu = nn.PReLU(self.num_parameters)

    def forward(self, x):
        dev = x.device
        if self.prelu.weight.device != dev:
            self.prelu.weight = self.prelu.weight.to(dev)
        a = self.prelu.weight.reshape(-1)
        C = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        y = torch.empty_like(x)
        sp, num_slabs, block, tail_mask = _plan(HW)
        _tanh_prelu_slab[(C * num_slabs,)](
            x, a, y, HW,
            NUM_SLABS=num_slabs,
            SP=sp,
            BLOCK=block,
            TAIL_MASK=tail_mask,
        )
        return y
