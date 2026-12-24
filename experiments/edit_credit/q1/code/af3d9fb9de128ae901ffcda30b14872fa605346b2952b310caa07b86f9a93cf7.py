import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_small(x_ptr, out_ptr, cols, rows, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    vals = tl.load(x_ptr + row * cols + offs, mask=mask, other=1.0)
    vals = tl.ceil(vals)
    result = tl.exp(tl.sum(tl.log(vals), axis=0))
    tl.store(out_ptr + row, result)


@triton.jit
def _ceil_prod_large(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    num = tl.num_programs(0)
    for r in range(p, 256, num):
        total = 0.0
        for b in range(0, cols, BLOCK):
            offs = b + tl.arange(0, BLOCK)
            mask = offs < cols
            vals = tl.load(x_ptr + r * cols + offs, mask=mask, other=1.0)
            vals = tl.ceil(vals)
            total += tl.sum(tl.log(vals), axis=0)
        tl.store(out_ptr + r, tl.exp(total))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows, 1), device=x.device, dtype=x.dtype)
        BLOCK = max(1, triton.next_power_of_2(cols))
        if rows <= 16384:
            _ceil_prod_small[(rows,)](x, out, cols, rows, BLOCK=BLOCK)
        else:
            _ceil_prod_large[(256,)](x, out, cols, BLOCK=1024)
        return out
