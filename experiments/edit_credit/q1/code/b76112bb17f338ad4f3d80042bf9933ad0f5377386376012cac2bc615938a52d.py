import torch
import triton
import triton.language as tl


@triton.jit
def _cos_max_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    c = tl.cos(x)
    result = tl.max(c, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _cos_max_kernel[(M,)](x, out, N, BLOCK=BLOCK)
        return out
