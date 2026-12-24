import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_kernel(x_ptr, o_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # relu then sign: 0 where x <= 0, 1 where x > 0
    r = tl.where(x > 0.0, 1.0, 0.0)
    tl.store(o_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 256
        # pick block size covering reasonable shapes without exceeding grid limits
        if n_elements <= 65535 * 256:
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            _relu_sign_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # fixed 256-program grid looping tiles with program index stride
            _relu_sign_loop_kernel[(256,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


@triton.jit
def _relu_sign_loop_kernel(x_ptr, o_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    tile_elems = BLOCK_SIZE * total_programs
    start0 = pid * BLOCK_SIZE
    for base in tl.range(0, n_elements, tile_elems):
        offsets = base + start0 + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        r = tl.where(x > 0.0, 1.0, 0.0)
        tl.store(o_ptr + offsets, r, mask=mask)
