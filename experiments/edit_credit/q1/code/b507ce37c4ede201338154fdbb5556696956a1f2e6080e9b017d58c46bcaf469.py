import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=float('inf'))
    m = tl.min(x, axis=0)
    tl.store(out_ptr + pid, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        ndim = len(shape)
        # x has shape (32, 16, 5, 5); min over dim=1 -> (32, 5, 5)
        leading = shape[0]
        inner = shape[2] * shape[3]
        mid = shape[1]
        out_shape = (leading, shape[2], shape[3])
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        grid = (leading,)
        _min_mul_kernel[grid](x, out, leading, inner, BLOCK=32)
        return out
