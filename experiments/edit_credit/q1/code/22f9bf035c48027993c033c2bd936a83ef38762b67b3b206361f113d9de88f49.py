import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, C, D, B: tl.constexpr):
    pid = tl.program_id(0)
    a = pid // (C * D)
    cd = pid % (C * D)
    c = cd // D
    d = cd % D
    offs = tl.arange(0, B)
    x = tl.load(x_ptr + ((a * B + offs) * C + c) * D + d)
    m = tl.min(x, axis=0)
    tl.store(out_ptr + pid, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        a, b, c, d = x.shape
        out = torch.empty((a, c, d), dtype=x.dtype, device=x.device)
        grid = (a * c * d,)
        _min_mul_kernel[grid](x, out, c, d, B=b)
        return out
