import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _remainder_tanh_kernel(x_ptr, out_ptr, n_elements, denominator, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    n_blocks = tl.cdiv(n_elements, BLOCK)
    for b in range(pid, n_blocks, num_progs):
        offs = b * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # torch.remainder: result has the sign of the divisor (denominator > 0)
        q = tl.math.floor(x / denominator)
        r = x - q * denominator
        y = tl.math.tanh(r)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _remainder_tanh_kernel[grid](
            x, out, n_elements, self.denominator, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
