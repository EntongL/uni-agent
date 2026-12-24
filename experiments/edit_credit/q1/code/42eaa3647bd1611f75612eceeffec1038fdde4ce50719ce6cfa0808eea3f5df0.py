import torch
import triton
import triton.language as tl


@triton.jit
def _detach_where_kernel(x_ptr, cond_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    num_progs = tl.num_programs(0)
    step = num_progs * BLOCK_SIZE
    for base in tl.range(start, n_elements, step):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        c = tl.load(cond_ptr + offs, mask=mask)
        res = tl.where(c, x, x * 0.5)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super().__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        out = torch.empty_like(x)
        n = x.numel()
        x_f = x.reshape(-1)
        cond_f = condition.reshape(-1)
        out_f = out.reshape(-1)
        BLOCK_SIZE = 256
        grid = (256,)
        _detach_where_kernel[grid](x_f, cond_f, out_f, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
