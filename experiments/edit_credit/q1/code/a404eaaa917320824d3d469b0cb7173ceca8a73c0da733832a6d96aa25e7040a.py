import torch
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, cond_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    tile = n_elements // num_progs
    start = pid * tile
    end = start + tile
    if pid == num_progs - 1:
        end = n_elements
    offs = start + tl.arange(0, BLOCK_SIZE)
    while start < end:
        mask = offs < end
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        c = tl.load(cond_ptr + offs, mask=mask, other=0)
        result = tl.where(c, x, x * 0.5)
        tl.store(out_ptr + offs, result, mask=mask)
        offs += BLOCK_SIZE
        start += BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (256,)
        _where_kernel[grid](x, condition, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
