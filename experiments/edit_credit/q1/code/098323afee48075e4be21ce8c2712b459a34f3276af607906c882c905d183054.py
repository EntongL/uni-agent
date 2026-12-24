import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    mn = tl.full([1], float('inf'), dtype=tl.float32)
    for i in range(0, N, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=float('inf'))
        mn = tl.minimum(mn, tl.min(vals))
    tl.store(out_ptr + row, tl.min(mn) * tl.min(mn))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        outer = shape[0]
        flat = x.reshape(outer, -1)
        N = flat.shape[1]
        out = torch.empty(outer, device=x.device, dtype=x.dtype)
        _min_mul_kernel[(outer,)](flat, out, N, BLOCK=256)
        return out.reshape(shape[0])
