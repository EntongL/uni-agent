import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(x_ptr, out_ptr, n, dim_size):
    pid = tl.program_id(0)
    i = pid
    if i < n:
        v = tl.load(x_ptr + i)
        v = tl.floor(v)
        for k in range(dim_size):
            tl.store(out_ptr + i * dim_size + k, v)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((x.shape[0], self.dim_size), dtype=x.dtype, device=x.device)
        _floor_stack_kernel[(n,)](x, out, n, self.dim_size)
        return out
