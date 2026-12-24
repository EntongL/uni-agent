import torch
import triton
import triton.language as tl


@triton.jit
def _where_scalar_kernel(x_ptr, cond_ptr, out_ptr, BLOCK: tl.constexpr):
    for i in range(0, BLOCK):
        x_val = tl.load(x_ptr + i)
        c_val = tl.load(cond_ptr + i)
        if c_val:
            tl.store(out_ptr + i, tl.full((1,), x_val, dtype=x_val.dtype))
        else:
            tl.store(out_ptr + i, x_val * 0.5)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        out = torch.empty_like(x)
        _where_scalar_kernel[(1,)](x, condition, out, BLOCK=128)
        return out
