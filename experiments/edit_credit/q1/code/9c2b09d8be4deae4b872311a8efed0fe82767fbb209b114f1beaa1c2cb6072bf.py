import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_x = tl.num_programs(0)
    for idx in range(pid, M * N, num_x):
        row = idx // N
        col = idx % N
        x_val = tl.load(x_ptr + row)
        y_val = tl.load(y_ptr + col)
        q = tl.math.floor(x_val / y_val)
        res = x_val - q * y_val
        tl.store(out_ptr + idx, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = (256,)
        _meshgrid_fmod_kernel[grid](x, y, out, M, N, BLOCK=1)
        return out
