import torch
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, cond_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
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
        n_elem = x.numel()
        x_flat = x.reshape(-1)
        cond_flat = condition.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _where_kernel[grid](x_flat, cond_flat, out_flat, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
