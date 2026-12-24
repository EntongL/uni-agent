import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, y_ptr, condition, n_elements,
                       d0, d1, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in tl.range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        # out linear index -> output (r, c); source is the rolled (floored) value
        r = offs // d1
        c = offs - r * d1
        sr = ((r - s0) % d0) * d1 + ((c - s1) % d1)
        xv = tl.load(x_ptr + sr, mask=mask)
        yv = tl.where(xv > condition, xv, condition)
        tl.store(y_ptr + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        d0 = x.shape[0]
        d1 = x.shape[1] if nd > 1 else 1
        n_elements = x.numel()
        condition = float(self.condition_tensor)

        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _where_roll_kernel[grid](x, y, condition, n_elements,
                                 d0, d1, self.shift[0], self.shift[1],
                                 BLOCK_SIZE=BLOCK_SIZE)
        return y
